#include "dgemm.h"
#include "arithmetic/bounds/certify.h"
#include "arithmetic/bounds/plan_bits.h"
#include "arithmetic/crt/partial.h"
#include "arithmetic/rounding/epilogue.h"
#include "blas/complex/expand.h"
#include "blas/gemm/layout.h"
#include "dispatcher/features/product_stats.h"
#include "dispatcher/features/scan_stats.h"
#include "dispatcher/planner/contract_check.h"
#include "kernels/common/current_caps.h"
#include "kernels/sm120/complex/gaussian.h"
#include "kernels/sm120/crt_fused/fused_v1.h"
#include "kernels/sm120/crt_v0/crt_pack.h"
#include "kernels/sm120/encode/encode.h"
#include "kernels/sm120/guard/guard.h"
#include "kernels/sm120/outlier/outlier_pack.h"
#include "kernels/sm120/repair/repair.h"
#include "kernels/sm120/strassen/strassen.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <list>
#include <memory>

namespace residuum::blas {
namespace {

using namespace residuum::arith;
using namespace residuum::sm120;
using namespace residuum::dispatch;
using runtime::CallTrace;
using runtime::Prepared;
using runtime::Stage;

// 0 = N, 1 = T (C is T for real data), -1 = invalid.
int parse_op(char c) {
  switch (c) {
  case 'N':
  case 'n':
    return 0;
  case 'T':
  case 't':
  case 'C':
  case 'c':
    return 1;
  default:
    return -1;
  }
}

// Validated arguments; op(X) = X^T is absorbed in scan and encode.
struct Args {
  cudaStream_t s;
  int ta, tb;
  int64_t m, n, k;
  double alpha;
  const double *A;
  int64_t lda;
  const double *B;
  int64_t ldb;
  double beta;
  double *C;
  int64_t ldc;
};

// Statistics buffer (M1Workspace::head). It survives the workspace that is
// allocated once the plan is known.
struct Head {
  ProblemStats *stats;
  int *ok; // FixedPlan verdict
  VecNorm *norm_a, *norm_b;
  VecNorm *dense_a, *dense_b;    // outlier split: norms of the dense parts,
  uint64_t *value_a, *value_b;   // removed elements
  int32_t *index_a, *index_b;    // and their positions
  repair::Counts *counts;        // repairs: elements that each basis leaves unproved,
  uint64_t *found;
  repair::Element *list;         // and those of the chosen one
  VecNorm *parts; // chunk norms of the sides whose vectors are stored as rows
  float *l2_a, *l2_b, *l2_parts; // optional scaled L2^2 for Cauchy-Schwarz NativeLevel
  CsNorm *cs_a, *cs_b;           // one-pass CS norms (reuses parts as CsPart scratch)
};
size_t map_head(const ProblemDesc &d, bool split, void *base, Head *h, bool repairs = false,
                bool complex = false, bool l2 = false) {
  size_t off = 0;
  auto take = [&](auto *&p, int64_t count) {
    using T = std::remove_reference_t<decltype(*p)>;
    p = reinterpret_cast<T *>(static_cast<uint8_t *>(base) + off);
    off = (off + size_t(count) * sizeof(T) + 255) & ~size_t(255);
  };
  const int64_t t = split ? kOutliers : 0;
  take(h->stats, 1);
  take(h->ok, 1);
  take(h->norm_a, d.m);
  take(h->norm_b, d.n);
  take(h->dense_a, split ? d.m : 0);
  take(h->dense_b, split ? d.n : 0);
  take(h->value_a, d.m * t);
  take(h->value_b, d.n * t);
  take(h->index_a, d.m * t);
  take(h->index_b, d.n * t);
  take(h->counts, repairs);
  take(h->found, repairs);
  take(h->list, repairs ? repair_limit(d.m, d.n) : 0);
  const int64_t nparts = std::max(
      d.trans_a ? 0 : row_parts(d.m, d.k),
      !d.trans_b ? 0 : complex ? row_parts(2 * d.n, d.k / 2) : row_parts(d.n, d.k));
  take(h->parts, nparts);
  take(h->l2_a, l2 ? d.m : 0);
  take(h->l2_b, l2 ? d.n : 0);
  take(h->l2_parts, l2 ? nparts : 0);
  take(h->cs_a, l2 ? d.m : 0);
  take(h->cs_b, l2 ? d.n : 0);
  return off;
}

bool capturing(cudaStream_t s) {
  cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
  return cudaStreamIsCapturing(s, &st) == cudaSuccess && st != cudaStreamCaptureStatusNone;
}

// K panels with scales of their own: where to start, the shortest one (what the encoder and the
// layout take) and how many at most, for the memory of their statistics.
constexpr int64_t kFirstPanels = 8, kShortest = 128;
constexpr int kMostPanels = 32;

// One emulated call: gather statistics, settle on a plan, execute it.
struct Driver {
  Args x;
  const DgemmPlan &plan;
  DgemmDiag &d;
  M1Workspace &ws;
  CallTrace &trace;
  ProblemDesc desc{x.m, x.n, x.k, x.ta, x.tb};
  const Prepared *pa = plan.prep_a, *pb = plan.prep_b; // null once the call goes on without them

  Head h{};
  const VecNorm *norm_a = nullptr, *norm_b = nullptr; // of what gets encoded
  OutlierList list_a{}, list_b{};
  KernelPlan kp{};
  const basis::Table *t = nullptr;
  GemmLayout w{};
  uint8_t *base = nullptr;
  int32_t *exp_a = nullptr, *exp_b = nullptr;
  bool want_l2 = false;
  bool fast_cs_scan = false;

  // Statistics buffer. False: out of memory.
  bool ensure_head(size_t bytes) {
    d.head_bytes = std::max(d.head_bytes, bytes);
    return !ws.ensure_head(bytes);
  }
  int32_t *dev(int64_t off) const { return reinterpret_cast<int32_t *>(base + off); }
  int64_t rows_a() const { return x.ta ? x.k : x.m; }
  int64_t cols_a() const { return x.ta ? x.m : x.k; }
  int64_t rows_b() const { return x.tb ? x.n : x.k; }
  int64_t cols_b() const { return x.tb ? x.k : x.n; }

  // The real form of the complex operands takes their place. AllocFailed: nothing changed.
  bool expanded = !plan.complex;
  M1Status expand() {
    if (expanded)
      return M1Status::Ok;
    const ComplexSource &z = *plan.complex;
    const int64_t m = x.m / 2, k = x.k / 2;
    const size_t a = (size_t(expanded_a_elements(m, k)) * 8 + 255) & ~size_t(255),
                 bytes = a + size_t(expanded_b_elements(z.transb, x.n, k)) * 8;
    if (z.real_form->ensure(bytes))
      return M1Status::AllocFailed;
    auto *at = static_cast<uint8_t *>(z.real_form->ptr);
    RealView A, B;
    const int mark = trace.begin(x.s, Stage::Encode);
    if (expand_a(x.s, z.transa, m, k, z.A, z.lda, reinterpret_cast<double *>(at), &A) ||
        expand_b(x.s, z.transb, x.n, k, z.B, z.ldb, reinterpret_cast<double *>(at + a), &B))
      return M1Status::ExecutionFailed;
    trace.end(x.s, mark);
    x.A = A.x, x.lda = A.ld, x.B = B.x, x.ldb = B.ld;
    d.real_form_bytes = bytes;
    expanded = true;
    return M1Status::Ok;
  }

  // Before expand(): rows 2i and 2i + 1 of the real op(A) hold the same magnitudes, those of
  // row i of the complex one, and a column of op(B) those of the complex column.
  SideScan side_a() const {
    if (!expanded)
      return {x.ta, rows_a(), cols_a() / 2, x.A, x.lda, h.norm_a, &h.stats->a, !x.ta, 2};
    return {x.ta, rows_a(), cols_a(), x.A, x.lda, h.norm_a, &h.stats->a, 0, 1,
            want_l2 ? h.l2_a : nullptr};
  }
  SideScan side_b() const {
    if (!expanded && x.tb)
      return {0, 2 * x.n, x.k / 2, x.B, x.ldb, h.norm_b, &h.stats->b, 1, 1};
    return {!x.tb, rows_b(), cols_b(), x.B, x.ldb, h.norm_b, &h.stats->b, 0, 1,
            want_l2 ? h.l2_b : nullptr};
  }
  // Statistics of both operands; a prepared one brings its own.
  bool scan() {
    const int mark = trace.begin(x.s, Stage::Scan);
    auto known = [&](const Prepared *p, SideStats *out) {
      return cudaMemcpyAsync(out, p->side, sizeof(SideStats), cudaMemcpyDeviceToDevice,
                             x.s) == cudaSuccess;
    };
    norm_a = pa ? pa->norms : h.norm_a;
    norm_b = pb ? pb->norms : h.norm_b;
    SideScan sides[2];
    int count = 0;
    if (!pa)
      sides[count++] = side_a();
    if (!pb)
      sides[count++] = side_b();
    if (cudaMemsetAsync(h.stats, 0, sizeof(ProblemStats), x.s) || (pa && !known(pa, &h.stats->a)) ||
        (pb && !known(pb, &h.stats->b)) ||
        (count && scan_sides(x.s, sides, count, h.parts, want_l2 ? h.l2_parts : nullptr)))
      return false;
    trace.end(x.s, mark);
    return true;
  }
  // Statistics of the dense parts, lists of the removed elements.
  bool split() {
    list_a = {h.index_a, h.value_a};
    list_b = {h.index_b, h.value_b};
    norm_a = h.dense_a;
    norm_b = h.dense_b;
    auto *const split = &h.stats->split; // zero since scan()
    return !split_sides(x.s, {side_a(), h.dense_a, h.index_a, h.value_a, &split->gap_a},
                        {side_b(), h.dense_b, h.index_b, h.value_b, &split->gap_b}, &split->outliers);
  }
  // Lower bound of |A||B|. It borrows the workspace.
  bool add_window(int window, uint32_t used) {
    return !scan_product_stats(x.s, x.ta, x.tb, x.m, x.n, x.k, x.A, x.lda, x.B, x.ldb,
                               norm_a, norm_b, window, used, ws.ptr, &h.stats->product);
  }

  // Expected errors at sampled elements. It borrows the workspace too.
  bool sample() {
    return !scan_error_sample(x.s, x.ta, x.tb, x.m, x.n, x.k, x.A, x.lda, x.B, x.ldb, norm_a,
                              norm_b, ws.ptr, &h.stats->sample, want_l2 ? h.l2_a : nullptr,
                              want_l2 ? h.l2_b : nullptr);
  }

  // Follows a failed attempt, whose codes are still in the workspace. Leaves kp alone if
  // too many elements would need a repair. false = device error.
  bool cramped = false; // a plan with repairs exists, but not within the workspace limit
  bool repair_plan(const Contract &want, const DeviceCaps &caps) {
    RepairBudget q[kMaxBudgets];
    const int number = repair_budgets(desc, d.stats, q);
    if (!number)
      return true;
    const ProductCodes codes = product_codes(x.m, x.n, x.k, ws.ptr);
    const int shift = d.stats.product.shift;
    repair::Counts c;
    if ((d.stats.product.zero_pairs &&
         scan_product_support(x.s, x.ta, x.tb, x.m, x.n, x.k, x.A, x.lda, x.B, x.ldb, norm_a,
                              norm_b, ws.ptr)) ||
        repair::count(x.s, x.m, x.n, x.k, codes, norm_a, norm_b, shift, d.stats.split, q, number,
                      h.counts) ||
        cudaMemcpyAsync(&c, h.counts, sizeof(c), cudaMemcpyDeviceToHost, x.s) ||
        cudaStreamSynchronize(x.s))
      return false;
    for (uint64_t i = 0; i < c.hopeless; ++i)
      c.failing[i] = UINT64_MAX;
    KernelPlan r;
    if (plan_select_repaired(desc, want, d.stats, caps, q, number, c.failing, &r))
      return false;
    if (r.scheme != Scheme::ModularCRT) {
      cramped |= r.fallback_reason == RejectReason::Workspace;
      return true;
    }
    kp = r;
    return !kp.repaired ||
           !repair::collect(x.s, x.m, x.n, x.k, codes, norm_a, norm_b, shift, d.stats.split, kp.qa,
                            kp.qb, repair_limit(x.m, x.n), h.found, h.list);
  }

  M1Status fallback() {
    if (!plan.native)
      return kp.fallback_reason == RejectReason::NonFinite ? M1Status::NonFinite
                                                           : M1Status::PlanRejected;
    d.path = DgemmPath::Native;
    if (plan.alpha_at) // a FixedPlan that says native
      return native_dgemm_at(plan.native, x.s, x.ta, x.tb, x.m, x.n, x.k, plan.alpha_at, x.A,
                             x.lda, x.B, x.ldb, plan.beta_at, x.C, x.ldc)
                 ? M1Status::ExecutionFailed
                 : M1Status::Ok;
    const int mark = trace.begin(x.s, Stage::Native);
    if (native_dgemm(plan.native, x.s, x.ta, x.tb, x.m, x.n, x.k, x.alpha, x.A, x.lda,
                     x.B, x.ldb, x.beta, x.C, x.ldc))
      return M1Status::ExecutionFailed;
    trace.end(x.s, mark);
    return M1Status::Ok;
  }

  // Native from the start: nothing was read and no kernel was launched.
  M1Status refuse(RejectReason why) {
    kp = {};
    kp.scheme = Scheme::Native;
    kp.fallback_reason = why;
    d.kernel_plan = kp;
    return fallback();
  }

  // Workspace slices of the plan.
  bool allocate() {
    if (!plan_layout(kp, desc, &w))
      return false;
    d.stages.workspace_bytes = size_t(w.bytes);
    if (ws.ensure(size_t(w.bytes)))
      return false;
    base = static_cast<uint8_t *>(ws.ptr);
    exp_a = pa ? pa->exp : dev(w.a);
    exp_b = pb ? pb->exp : dev(w.b);
    return true;
  }
  bool exponents() {
    if (kp.cs_scaling) {
      const float log2_R = float(std::log2(cs_radius(kp.basis_s, x.k)));
      if (fast_cs_scan)
        return !vector_exponents_cs_norms(x.s, x.m, h.cs_a, exp_a, x.n, h.cs_b, exp_b, log2_R);
      return !vector_exponents_cs_pair(x.s, x.m, norm_a, h.l2_a, exp_a, x.n, norm_b, h.l2_b,
                                       exp_b, log2_R);
    }
    if (!pa && !pb)
      return !vector_exponents_pair(x.s, x.m, norm_a, kp.qa, exp_a, x.n, norm_b, kp.qb, exp_b,
                                    kp.outliers);
    return (pa || !vector_exponents(x.s, x.m, norm_a, kp.qa, exp_a, kp.outliers)) &&
           (pb || !vector_exponents(x.s, x.n, norm_b, kp.qb, exp_b, kp.outliers));
  }
  // DgemmPlan::most_block for a plan that is settled. Left alone if it does not fit.
  void cut_blocks() {
    if (!plan.most_block || kp.scheme != Scheme::ModularCRT || kp.prepared || kp.variant)
      return;
    KernelPlan p = kp;
    p.strassen = 0, p.modulus_group = p.basis_s;
    p.block_m = std::min(p.block_m, plan.most_block), p.block_n = std::min(p.block_n, plan.most_block);
    if (plan.most_k)
      p.block_k = std::min(p.block_k, plan.most_k);
    GemmLayout l;
    if (!plan_layout(p, desc, &l) ||
        (plan.contract->workspace_limit && uint64_t(l.bytes) > plan.contract->workspace_limit))
      return;
    p.workspace_bytes = uint64_t(l.bytes);
    kp = p;
  }
  void report() {
    d.stages.qa = kp.qa;
    d.stages.qb = kp.qb;
    std::memcpy(d.stages.chunk, kp.chunk, sizeof(kp.chunk));
  }

  bool read() { // waits for the statistics
    return !cudaMemcpyAsync(&d.stats, h.stats, sizeof(ProblemStats), cudaMemcpyDeviceToHost, x.s) &&
           !cudaStreamSynchronize(x.s);
  }
  int select(const Contract &want, const DeviceCaps &caps) {
    const PreparedBits have{pa ? pa->s : 0, pa ? pa->q : 0, pb ? pb->s : 0, pb ? pb->q : 0};
    return pa || pb   ? plan_select_prepared(desc, want, d.stats, caps, have, &kp)
           : plan.cache ? plan.cache->select(desc, want, d.stats, caps, &kp)
                        : plan_select(desc, want, d.stats, caps, &kp);
  }
  M1Status search(const Contract &want, const DeviceCaps &caps, bool may_split, bool may_repair);
  M1Status run_scaled(const DeviceCaps &caps, bool *done);
  M1Status run_fixed_moduli(const DeviceCaps &caps);
  M1Status run_sync();
  M1Status run_fixed();
  M1Status run_basis();
  bool execute(double *C, int64_t ldc, const Epilogue &epi, const arith::PartialSum *part = nullptr);
  bool execute_strassen(double *C, int64_t ldc, const Epilogue &epi);
  bool execute_gaussian(const GaussianPlan &g, bool *done);
};

// 2M instead of the plan kp. Leaves everything as it was, *done = false, if the memory is
// missing. false = device error.
bool Driver::execute_gaussian(const GaussianPlan &g, bool *done) {
  *done = false;
  const ComplexSource &z = *plan.complex;
  const int64_t m = x.m / 2, n = x.n, k = x.k / 2, len = gaussian::padded(k);
  int64_t off = 0;
  bool fits = true;
  auto take = [&](int64_t a, int64_t b, int64_t each) {
    int64_t bytes = 0;
    const int64_t at = off;
    fits = fits && mul_nonneg(a, b, &bytes) && mul_nonneg(bytes, each, &bytes) &&
           bytes < INT64_MAX / 8 && off < INT64_MAX / 8;
    off += fits ? (bytes + 255) & ~int64_t(255) : 0;
    return at;
  };
  const int64_t at_a = take(m, len, 2 * g.s), at_b = take(n, len, 2 * g.s), at_r = take(m, n, 2 * g.s),
                at_ea = take(x.m, 1, 4), at_eb = take(n, 1, 4);
  const uint64_t limit = plan.contract->workspace_limit;
  if (!fits || (limit && uint64_t(off) > limit) || ws.ensure(size_t(off)))
    return true;
  *done = true;
  base = static_cast<uint8_t *>(ws.ptr);
  exp_a = dev(at_ea), exp_b = dev(at_eb);
  kp.gaussian = 1;
  kp.basis_s = kp.modulus_group = g.s;
  kp.qa = g.qa, kp.qb = g.qb;
  kp.strassen = 0;
  kp.workspace_bytes = uint64_t(off);
  std::memcpy(kp.chunk, g.chunk, sizeof(kp.chunk));
  d.stages.workspace_bytes = size_t(off);
  d.kernel_plan = kp;
  report();
  const basis::Table &table = *gaussian::find_table(g.s);
  auto *planes_a = reinterpret_cast<int8_t *>(base + at_a), *planes_b = reinterpret_cast<int8_t *>(base + at_b);
  uint8_t *R = base + at_r;
  if (!exponents())
    return false;
  int mark = trace.begin(x.s, Stage::Encode);
  // Rows 2i and 2i + 1 of the real form hold the same magnitudes: one scale.
  if (gaussian::encode(x.s, table, z.transa == 'N', z.transa == 'C', m, k, z.A, z.lda, exp_a, 2, kp.qa,
                       planes_a) ||
      gaussian::encode(x.s, table, z.transb != 'N', z.transb == 'C', n, k, z.B, z.ldb, exp_b, 1, kp.qb,
                       planes_b))
    return false;
  trace.end(x.s, mark);
  mark = trace.begin(x.s, Stage::Modgemm);
  if (modgemm_tn_batched(x.s, g.s, table.moduli, kp.chunk, m, n, len, planes_a, planes_b, R, m, 2))
    return false;
  trace.end(x.s, mark);
  mark = trace.begin(x.s, Stage::Crt);
  if (gaussian::crt_pack(x.s, table, m, n, R, exp_a, exp_b, x.C, x.ldc, make_epilogue(x.alpha, x.beta)))
    return false;
  trace.end(x.s, mark);
  return true;
}

// The plan kp for the statistics that scan() left in d.stats, and if that needs them, a lower
// bound of |A||B|, a split and repairs. kp.scheme == Native: nothing proves the contract.
M1Status Driver::search(const Contract &want, const DeviceCaps &caps, bool may_split,
                        bool may_repair) {
  // Lower bound of |A||B| if it can pay for itself: one INT8 plane, and more
  // windows only while nothing is provable. It borrows the workspace before the
  // final plan needs it; without memory the first plan stands.
  auto stuck_now = [&] {
    return kp.scheme == Scheme::Native && kp.fallback_reason == RejectReason::PBasisExhausted;
  };
  BoundCache *const bounds =
      pa && pb && want.accuracy == Accuracy::NativeCompat ? plan.bounds : nullptr;
  if (bounds && stuck_now())
    if (const auto it = bounds->find({pa->generation, pb->generation}); it != bounds->end()) {
      d.stats.product = it->second.stats;
      if (select(want, caps))
        return M1Status::InvalidValue;
      if (stuck_now()) // fewer windows than this needs: from the start, as without the entry
        d.stats.product = {};
    }
  const bool stuck = stuck_now();
  const bool useful = pa || pb ? stuck && want.accuracy == Accuracy::NativeCompat
                               : product_stats_useful(desc, want, d.stats, kp);
  const int64_t extra = useful ? product_scratch_bytes(x.m, x.n, x.k) : 0;
  const uint64_t limit = plan.contract->workspace_limit;
  M1Status form = M1Status::Ok; // of the real operands that the bound is computed from
  if (extra && (!limit || uint64_t(extra) <= limit) && !ws.ensure(size_t(extra)) &&
      (form = expand()) == M1Status::Ok) {
    const int mark = trace.begin(x.s, Stage::Product);
    const ProblemStats whole = d.stats;
    const VecNorm *full_a = norm_a, *full_b = norm_b;
    // Adds windows until a plan exists: first, the finer ones, the coarser ones.
    // false = device error.
    auto refine = [&](int first) {
      uint32_t used = 0;
      for (int i = 0; i < kMaxWindows; ++i) {
        const int window = (first + i) % kMaxWindows;
        if (!add_window(window, used) || !read() || select(want, caps))
          return false;
        if (kp.fallback_reason != RejectReason::PBasisExhausted)
          break;
        used |= 1u << window;
      }
      return true;
    };
    auto plain = [&] {
      norm_a = full_a;
      norm_b = full_b;
      return !cudaMemcpyAsync(h.stats, &whole, sizeof(whole), cudaMemcpyHostToDevice,
                              x.s) &&
             refine(first_window(whole.a, whole.b, x.k));
    };
    auto sparse = [&] { return split() && refine(1); }; // small digits (first_window)
    // |x|_1 / |x|_inf counts the large elements of a vector. If the product of
    // both counts stays below K, large elements rarely meet, digit windows come
    // out empty and the split goes first. This only orders the attempts.
    const bool split_first = may_split && double(whole.a.ratio) * 0x1p-32 *
                                                  double(whole.b.ratio) * 0x1p-32 <
                                              double(x.k);
    auto open = [&] {
      return may_split && kp.scheme == Scheme::Native &&
             kp.fallback_reason == RejectReason::PBasisExhausted;
    };
    // Few elements may stand in the way: prove one by one and repair the rest. Fewest are
    // left after a split. The order of the attempts depends on the data alone.
    if (split_first ? !sparse() || (may_repair && open() && !repair_plan(want, caps)) || (open() && !plain())
                    : !plain() || (open() && !sparse()))
      return M1Status::ExecutionFailed;
    if (may_repair && open() && !repair_plan(want, caps))
      return M1Status::ExecutionFailed;
    if (open() && cramped)
      kp.fallback_reason = RejectReason::Workspace;
    trace.end(x.s, mark);
    if (bounds && kp.scheme == Scheme::ModularCRT) {
      std::erase_if(*bounds, [](const auto &e) { return e.second.a.expired() || e.second.b.expired(); });
      bounds->insert_or_assign({pa->generation, pb->generation},
                               BoundEntry{d.stats.product, pa->alive, pb->alive});
    }
  }
  return form == M1Status::ExecutionFailed ? form : M1Status::Ok;
}

// K in panels, each a product of its own: scales, bits, moduli and outliers as its data need
// them (ADR-0017). Large and small blocks of one row then no longer share a scale. A panel that
// cannot be proved is halved. The bounds of the panels add up to the contract, and the products
// are added as integers, so that C is rounded once. *done = false: it cannot be proved this way
// or does not pay, or the memory is missing; C is as it was, but h and what it points to are
// lost. Everything is proved before anything is computed.
M1Status Driver::run_scaled(const DeviceCaps &caps, bool *done) {
  *done = false;
  const bool forced = plan.scaled_k > 0; // panels of this length, none is halved
  const auto round_up = [](int64_t k) { return (k + kShortest - 1) / kShortest * kShortest; };
  const int64_t width = forced ? plan.scaled_k : round_up((x.k + kFirstPanels - 1) / kFirstPanels);
  int64_t count = (x.k + width - 1) / width, most = kMostPanels;
  if (forced)
    most = count;
  else if (plan.tuning && plan.native)
    most = std::min(most, scaled_panels_worth(*plan.tuning, desc));
  if (count < 2 || count > most || count > INT32_MAX)
    return M1Status::Ok;
  const M1Status form = expand();
  if (form != M1Status::Ok)
    return form == M1Status::AllocFailed ? M1Status::Ok : form;
  const size_t sum_bytes = (size_t(x.m) * size_t(x.n) * sizeof(arith::Partial) + 255) & ~size_t(255);
  Contract want = proved(*plan.contract);
  want.term = true;
  if (want.workspace_limit) {
    if (want.workspace_limit <= sum_bytes)
      return M1Status::Ok;
    want.workspace_limit -= sum_bytes;
  }
  DgemmPlan inner;
  inner.contract = &want;
  inner.cache = plan.cache;
  inner.most_block = plan.most_block, inner.most_k = plan.most_k;
  Head unused;
  const size_t each = map_head({x.m, x.n, width, x.ta, x.tb}, true, nullptr, &unused);
  most = std::min(most, round_up(x.k) / kShortest);
  if (!ensure_head(each * size_t(most)))
    return M1Status::Ok;
  struct Panel {
    int64_t k0;
    int slot; // of the statistics
    DgemmDiag diag;
    std::unique_ptr<Driver> run;
  };
  std::list<Panel> panels; // ascending k0; elements never move
  // Statistics of the panel, on their way to diag.stats.
  auto open = [&](Panel &p, int64_t length) {
    Args y = x;
    y.k = length;
    y.A += x.ta ? p.k0 : cm_offset(0, p.k0, x.lda);
    y.B += x.tb ? cm_offset(0, p.k0, x.ldb) : p.k0;
    p.diag = {};
    p.run.reset(new Driver{y, inner, p.diag, ws, trace});
    map_head(p.run->desc, true, static_cast<uint8_t *>(ws.head) + each * size_t(p.slot), &p.run->h);
    return p.run->scan() && !cudaMemcpyAsync(&p.diag.stats, p.run->h.stats, sizeof(ProblemStats),
                                             cudaMemcpyDeviceToHost, x.s);
  };
  auto wait = [&] {
    const int mark = trace.begin(x.s, Stage::Sync);
    const bool ok = !cudaStreamSynchronize(x.s);
    trace.end(x.s, mark);
    return ok;
  };
  for (int p = 0; p < int(count); ++p) {
    panels.push_back({p * width, p, {}, nullptr});
    if (!open(panels.back(), std::min(width, x.k - p * width)))
      return M1Status::ExecutionFailed;
  }
  if (!wait())
    return M1Status::ExecutionFailed;
  size_t body = 0;
  const Driver *widest = nullptr;
  uint32_t windows = 0;
  int32_t outliers = 0;
  for (auto p = panels.begin(); p != panels.end();) {
    Driver &r = *p->run;
    if (r.select(want, caps))
      return M1Status::InvalidValue;
    if (const M1Status rc = r.search(want, caps, true, false); rc != M1Status::Ok)
      return rc;
    if (r.kp.scheme == Scheme::ModularCRT && r.kp.strassen) {
      r.kp.strassen = 0;
      if (!plan_blocks(r.desc, want.workspace_limit, &r.kp))
        return M1Status::Ok;
    }
    if (r.kp.scheme != Scheme::ModularCRT) {
      const int64_t whole = r.x.k, half = round_up((whole + 1) / 2);
      if (forced || r.kp.fallback_reason != RejectReason::PBasisExhausted || half >= whole || count == most)
        return M1Status::Ok;
      const auto second = panels.insert(std::next(p), Panel{p->k0 + half, int(count++), {}, nullptr});
      if (!open(*p, half) || !open(*second, whole - half) || !wait())
        return M1Status::ExecutionFailed;
      continue; // with the first half
    }
    r.cut_blocks();
    body = std::max(body, (size_t(r.kp.workspace_bytes) + 255) & ~size_t(255));
    windows |= r.kp.windows, outliers = std::max(outliers, r.kp.outliers);
    if (!widest || r.kp.basis_s > widest->kp.basis_s)
      widest = &r;
    ++p;
  }
  if (ws.ensure(body + sum_bytes))
    return M1Status::Ok;
  *done = true;
  kp = widest->kp;
  int64_t shortest = x.k; // but for the last panel, which has what is left of K
  for (auto p = panels.begin(); p != std::prev(panels.end()); ++p)
    shortest = std::min(shortest, p->run->x.k);
  kp.scaled_k = shortest;
  kp.windows = windows, kp.outliers = outliers;
  kp.workspace_bytes = body + sum_bytes;
  d.kernel_plan = kp;
  d.stages.workspace_bytes = body + sum_bytes;
  report();
  const Epilogue epi = make_epilogue(x.alpha, x.beta);
  arith::PartialSum to{reinterpret_cast<arith::Partial *>(static_cast<uint8_t *>(ws.ptr) + body), x.m, true, false};
  for (Panel &p : panels) {
    to.last = &p == &panels.back();
    if (!p.run->allocate() || !p.run->exponents() || !p.run->execute(x.C, x.ldc, epi, &to))
      return M1Status::ExecutionFailed;
    to.first = false;
  }
  return M1Status::Ok;
}

// Fast zero-sync path for FixedModuli: per-vector Cauchy-Schwarz scaling on GPU.
// Internal equal-moduli benchmark path: requires finite inputs (no host sync to check NaN/Inf).
M1Status Driver::run_fixed_moduli(const DeviceCaps &caps) {
  const int s = plan.contract->moduli;
  t = find_basis(s);
  if (!t || !arch_supported(caps))
    return M1Status::PlanRejected;
  double log2_P = 0.0;
  for (int l = 0; l < s; ++l)
    log2_P += std::log2(double(t->moduli[l]));
  const double R = std::exp2(0.5 * (log2_P - 1.0)) * (1.0 - 1e-3) - 0.5 * std::sqrt(double(x.k));
  if (!(R > 1.0))
    return M1Status::PlanRejected;
  const float log2_R = float(std::log2(R));
  const int max_q = std::min(127, int(std::floor(log2_R)) + 1);
  kp = {};
  kp.scheme = Scheme::ModularCRT;
  kp.arch = 120;
  kp.basis_s = kp.modulus_group = s;
  kp.tile_m = kp.tile_n = 128;
  kp.tile_k = 64;
  kp.stages = 3;
  kp.qa = kp.qb = max_q;
  kp.sum_length = x.k;
  kp.strassen = plan.strassen == 1 || (plan.strassen < 0 && std::min({x.m, x.n, x.k}) >= kStrassenMin);
  for (int l = 0; l < s; ++l)
    kp.chunk[l] = int(t->safe_k[l]) / kp.tile_k * kp.tile_k;
  if (!plan_blocks(desc, plan.contract->workspace_limit, &kp, plan.panel_k))
    return M1Status::PlanRejected;
  cut_blocks();
  while (!allocate())
    if (!plan_blocks(desc, kp.strassen ? kp.workspace_bytes - 1 : kp.workspace_bytes / 2, &kp))
      return fallback();
  const int64_t need_a = x.ta ? 0 : cs_scratch_bytes(rows_a(), cols_a());
  const int64_t need_b = !x.tb ? 0 : cs_scratch_bytes(rows_b(), cols_b());
  const int64_t need_sc = std::max(need_a, need_b);
  if (need_sc > 0 && !ensure_head(size_t(need_sc)))
    return M1Status::AllocFailed;
  d.kernel_plan = kp;
  report();
  const int mark = trace.begin(x.s, Stage::Scan);
  if (scan_exponents_cs(x.s, x.ta, rows_a(), cols_a(), x.A, x.lda, log2_R, exp_a, ws.head) ||
      scan_exponents_cs(x.s, !x.tb, rows_b(), cols_b(), x.B, x.ldb, log2_R, exp_b, ws.head))
    return M1Status::ExecutionFailed;
  trace.end(x.s, mark);
  return execute(x.C, x.ldc, make_epilogue(x.alpha, x.beta)) ? M1Status::Ok
                                                             : M1Status::ExecutionFailed;
}

// SyncPlan: read the statistics back and let the planner choose.
M1Status Driver::run_sync() {
  if (x.m > INT32_MAX || x.n > INT32_MAX || x.k > INT32_MAX)
    return M1Status::NotSupported;
  if (plan.contract->accuracy == Accuracy::FixedModuli && !pa && !pb && !plan.complex &&
      plan.variant == M1Variant::V0 && !plan.panel_k && plan.scaled_k <= 0) {
    DeviceCaps caps;
    if (!current_caps(&caps))
      return M1Status::ExecutionFailed;
    return run_fixed_moduli(caps);
  }
  // What is proved in the end: NativeLevel if its sample finds a plan, else NativeCompat.
  Contract contract = proved(*plan.contract);
  // Of the call as it was made: starting over from the source matrices must not lower the
  // accuracy that prepared calls promise.
  const bool prepared = plan.prep_a || plan.prep_b;
  if (plan.tuning && plan.native && !prepared && !plan.panel_k &&
      small_problem(*plan.tuning, desc, contract))
    return refuse(RejectReason::SmallProblem);
  const bool force_v1 = plan.variant == M1Variant::V1;
  const bool may_split =
      contract.accuracy == Accuracy::NativeCompat && !force_v1 && !pa && !pb;
  DeviceCaps caps;
  if (!current_caps(&caps))
    return M1Status::ExecutionFailed;
  if (may_split && plan.scaled_k > 0) { // asked for; before h, whose memory it uses
    bool done = false;
    if (const M1Status rc = run_scaled(caps, &done); rc != M1Status::Ok || done)
      return rc;
  }
  const int64_t scratch = error_sample_bytes(x.m, x.n, x.k);
  const bool sampled = plan.contract->accuracy == Accuracy::NativeLevel && may_split && !prepared && !plan.complex &&
                       plan.scaled_k <= 0 && scratch &&
                       (!contract.workspace_limit || uint64_t(scratch) <= contract.workspace_limit) &&
                       !ws.ensure(size_t(scratch));
  want_l2 = sampled;
  if (!ensure_head(map_head(desc, may_split, nullptr, &h, may_split, plan.complex, want_l2)))
    return M1Status::AllocFailed;
  map_head(desc, may_split, ws.head, &h, may_split, plan.complex, want_l2);
  Contract want = contract;
  if (force_v1)
    want.workspace_limit = 0;
  // Fast one-pass CS NativeLevel path for non-tiny matrices: reads A and B only once
  // (skipping the 2-pass column scan of scan_sides unless CS cannot decide).
  bool cs_settled = false;
  if (sampled && !force_v1 && std::min({x.m, x.n, x.k}) >= 256) {
    int mark = trace.begin(x.s, Stage::Scan);
    if (cudaMemsetAsync(h.stats, 0, sizeof(ProblemStats), x.s) ||
        scan_cs_norms(x.s, x.ta, rows_a(), cols_a(), x.A, x.lda, h.cs_a, &h.stats->a.nonzero,
                      &h.stats->a.nonfinite, h.parts) ||
        scan_cs_norms(x.s, !x.tb, rows_b(), cols_b(), x.B, x.ldb, h.cs_b, &h.stats->b.nonzero,
                      &h.stats->b.nonfinite, h.parts))
      return M1Status::ExecutionFailed;
    trace.end(x.s, mark);
    if (scan_error_sample_cs(x.s, x.ta, x.tb, x.m, x.n, x.k, x.A, x.lda, x.B, x.ldb, h.cs_a,
                             h.cs_b, ws.ptr, &h.stats->sample))
      return M1Status::ExecutionFailed;
    mark = trace.begin(x.s, Stage::Sync);
    if (!read())
      return M1Status::ExecutionFailed;
    trace.end(x.s, mark);
    if (d.stats.a.nonfinite || d.stats.b.nonfinite) {
      kp = {};
      kp.scheme = Scheme::Native;
      kp.fallback_reason = RejectReason::NonFinite;
      d.kernel_plan = kp;
      return fallback();
    }
    const ErrorSample &es = d.stats.sample;
    if (d.stats.a.nonzero && d.stats.b.nonzero && es.cs_valid && es.pairs && !es.unresolved) {
      int best_cs = 0;
      for (int s_id = kCsMinS; s_id <= 24; ++s_id)
        if (cs_radius(s_id, x.k) > 1.0 && double(es.cs_a[s_id]) + double(es.cs_b[s_id]) <= 1.0) {
          best_cs = s_id;
          break;
        }
      if (best_cs > 0) {
        const basis::Table *ct = find_basis(best_cs);
        const double r = cs_radius(best_cs, x.k);
        KernelPlan ckp{};
        ckp.scheme = Scheme::ModularCRT;
        ckp.arch = 120;
        ckp.basis_s = ckp.modulus_group = best_cs;
        ckp.tile_m = ckp.tile_n = 128;
        ckp.tile_k = 64;
        ckp.stages = 3;
        ckp.qa = ckp.qb = std::min(127, int(std::floor(std::log2(r))) + 1);
        ckp.sum_length = x.k;
        ckp.cs_scaling = 1;
        ckp.strassen = plan.strassen == 1 ||
                       (plan.strassen < 0 && std::min({x.m, x.n, x.k}) >= kStrassenMin);
        for (int l = 0; l < best_cs; ++l)
          ckp.chunk[l] = int(ct->safe_k[l]) / ckp.tile_k * ckp.tile_k;
        if (plan_blocks(desc, want.workspace_limit, &ckp, plan.panel_k)) {
          kp = ckp;
          contract.accuracy = Accuracy::NativeLevel;
          fast_cs_scan = true;
          cs_settled = true;
        }
      }
    }
  }
  if (!cs_settled) {
    if (!scan() || (sampled && !sample()))
      return M1Status::ExecutionFailed;
    int mark = trace.begin(x.s, Stage::Sync);
    if (!read())
      return M1Status::ExecutionFailed;
    trace.end(x.s, mark);
    // V1 is an explicit override for tests and ablation. The planner sizes V0, so
    // the workspace limit is applied to the V1 layout afterwards.
    if (sampled) {
      want.accuracy = Accuracy::NativeLevel;
      if (select(want, caps))
        return M1Status::InvalidValue;
      if (kp.scheme == Scheme::ModularCRT)
        contract.accuracy = Accuracy::NativeLevel;
      // Per-vector Cauchy-Schwarz scaling under NativeLevel: if it saves moduli over L-inf scaling
      // (or succeeds where L-inf could not), use it.
      const ErrorSample &es = d.stats.sample;
      if (!force_v1 && !d.stats.a.nonfinite && !d.stats.b.nonfinite && d.stats.a.nonzero &&
          d.stats.b.nonzero && es.cs_valid && es.pairs && !es.unresolved) {
        int best_cs = 0;
        for (int s_id = kCsMinS; s_id <= 24; ++s_id)
          if (cs_radius(s_id, x.k) > 1.0 && double(es.cs_a[s_id]) + double(es.cs_b[s_id]) <= 1.0) {
            best_cs = s_id;
            break;
          }
        if (best_cs > 0 && (kp.scheme != Scheme::ModularCRT || best_cs < kp.basis_s)) {
          const basis::Table *ct = find_basis(best_cs);
          const double r = cs_radius(best_cs, x.k);
          KernelPlan ckp{};
          ckp.scheme = Scheme::ModularCRT;
          ckp.arch = 120;
          ckp.basis_s = ckp.modulus_group = best_cs;
          ckp.tile_m = ckp.tile_n = 128;
          ckp.tile_k = 64;
          ckp.stages = 3;
          ckp.qa = ckp.qb = std::min(127, int(std::floor(std::log2(r))) + 1);
          ckp.sum_length = x.k;
          ckp.cs_scaling = 1;
          ckp.strassen = plan.strassen == 1 ||
                         (plan.strassen < 0 && std::min({x.m, x.n, x.k}) >= kStrassenMin);
          for (int l = 0; l < best_cs; ++l)
            ckp.chunk[l] = int(ct->safe_k[l]) / ckp.tile_k * ckp.tile_k;
          if (plan_blocks(desc, want.workspace_limit, &ckp, plan.panel_k)) {
            kp = ckp;
            contract.accuracy = Accuracy::NativeLevel;
          }
        }
      }
      if (contract.accuracy != Accuracy::NativeLevel)
        want.accuracy = contract.accuracy;
    }
    if (contract.accuracy != Accuracy::NativeLevel) {
      if (select(want, caps))
        return M1Status::InvalidValue;
      if (const M1Status rc = search(want, caps, may_split, may_split); rc != M1Status::Ok)
        return rc;
    }
  }
  // One scale per row and column is not enough: K in panels that have their own.
  if (may_split && !plan.panel_k && kp.scheme == Scheme::Native &&
      kp.fallback_reason == RejectReason::PBasisExhausted && !plan.scaled_k) {
    bool done = false;
    if (const M1Status rc = run_scaled(caps, &done); rc != M1Status::Ok || done)
      return rc;
  }
  if (kp.scheme == Scheme::ModularCRT &&
      (force_v1 || (plan.strassen >= 0 && !kp.outliers && !kp.prepared) ||
       plan.panel_k > 0)) {
    kp.strassen = !force_v1 && plan.strassen == 1;
    if (force_v1) {
      kp.variant = 1;
      kp.tile_m = 64;
      kp.tile_n = 32;
    }
    if (!plan_blocks(desc, contract.workspace_limit, &kp, plan.panel_k) ||
        !plan_certify(kp, desc, contract, d.stats)) {
      kp.scheme = Scheme::Native;
      kp.fallback_reason = RejectReason::Workspace;
    }
  }
  // A complex product in one piece: half the modular products with other moduli, if those
  // prove the contract as well. Strassen saves only an eighth.
  GaussianPlan g;
  if (plan.complex && !plan.complex->four_products && kp.scheme == Scheme::ModularCRT && !kp.outliers && !kp.pairwise &&
      kp.block_m == x.m && kp.block_n == x.n && kp.block_k == x.k &&
      plan_gaussian(desc, contract, d.stats, &g) && 16 * g.s < (kp.strassen ? 28 : 32) * kp.basis_s) {
    bool done;
    if (!execute_gaussian(g, &done))
      return M1Status::ExecutionFailed;
    if (done)
      return M1Status::Ok;
  }
  if (kp.scheme == Scheme::ModularCRT) {
    const M1Status form = expand(); // of the real operands
    if (form == M1Status::ExecutionFailed)
      return form;
    if (form != M1Status::Ok) {
      kp.scheme = Scheme::Native;
      kp.fallback_reason = RejectReason::Workspace;
    }
  }
  cut_blocks();
  // Out of device memory: halve the budget until the blocks fit. Strassen goes
  // first, the plain layout needs 4/7 of its planes.
  while (kp.scheme == Scheme::ModularCRT && !allocate())
    if (!plan_blocks(desc, kp.strassen ? kp.workspace_bytes - 1 : kp.workspace_bytes / 2,
                     &kp)) {
      kp.scheme = Scheme::Native;
      kp.fallback_reason = RejectReason::Workspace;
    }
  if ((pa || pb) && kp.scheme != Scheme::ModularCRT &&
      (kp.fallback_reason == RejectReason::PBasisExhausted ||
       kp.fallback_reason == RejectReason::Workspace)) {
    // Not with these bits: start over from the source matrices.
    pa = pb = nullptr;
    d.stats = {};
    return run_sync();
  }
  d.kernel_plan = kp;
  if (kp.scheme != Scheme::ModularCRT)
    return fallback();
  // The sample let it through; exact operands are proved all the same (unless CS scaling is used).
  d.estimated = contract.accuracy == Accuracy::NativeLevel &&
                (kp.cs_scaling ? (d.stats.a.nonzero && d.stats.b.nonzero)
                               : !contract_holds(proved(contract), d.stats, x.k, kp.qa, kp.qb));
  report();
  const Epilogue epi = make_epilogue(x.alpha, x.beta);
  if (kp.repaired) { // reads the old C
    const int mark = trace.begin(x.s, Stage::Crt);
    if (repair::compute(x.s, x.ta, x.tb, x.m, x.n, x.k, x.A, x.lda, x.B, x.ldb, x.C, x.ldc, epi,
                        kp.repaired, h.list))
      return M1Status::ExecutionFailed;
    trace.end(x.s, mark);
  }
  return exponents() && execute(x.C, x.ldc, epi) &&
                 (!kp.repaired || !repair::commit(x.s, x.m, kp.repaired, h.list, x.C, x.ldc))
             ? M1Status::Ok
             : M1Status::ExecutionFailed;
}

// FixedPlan: no host synchronization, one commit decided on the device.
M1Status Driver::run_fixed() {
  kp = *plan.fixed;
  d.kernel_plan = kp;
  if (kp.scheme == Scheme::Native)
    return fallback();
  // A plan that was found without windows, a split or prepared operands came from the sample.
  const bool sampled = plan.contract->accuracy == Accuracy::NativeLevel && !kp.windows && !kp.outliers && !kp.prepared;
  const Contract contract = sampled ? *plan.contract : proved(*plan.contract);
  size_t head = 0, body = 0;
  auto matches = [](const Prepared *p, int q, int s) { return !p || (p->q == q && p->s >= s); };
  if (kp.prepared != ((pa != nullptr) | (pb != nullptr) << 1) ||
      !matches(pa, kp.qa, kp.basis_s) || !matches(pb, kp.qb, kp.basis_s) ||
      !plan_certify_static(kp, desc, contract) ||
      !fixed_workspace(kp, desc, plan.native != nullptr, &head, &body) ||
      (plan.contract->workspace_limit && body > plan.contract->workspace_limit))
    return M1Status::PlanRejected;
  const size_t copy = (size_t(x.m) * size_t(x.n) * 8 + 255) & ~size_t(255);
  if (!ensure_head(head) || ws.ensure(body) || !allocate())
    return M1Status::AllocFailed;
  d.stages.workspace_bytes = body; // with the staging buffers
  auto *good = reinterpret_cast<double *>(base + body - copy * (plan.native ? 2 : 1));
  double *other = plan.native ? good + copy / 8 : nullptr;
  const Scalars scalars{x.alpha, x.beta, plan.alpha_at, plan.beta_at};
  want_l2 = kp.cs_scaling != 0;
  map_head(desc, kp.outliers != 0, ws.head, &h, false, false, want_l2);
  if (!scan() || (sampled && !sample()))
    return M1Status::ExecutionFailed;
  if (kp.outliers || kp.windows) {
    const int mark = trace.begin(x.s, Stage::Product);
    if (kp.outliers && !split())
      return M1Status::ExecutionFailed;
    uint32_t used = 0;
    for (int i = 0; i < kMaxWindows; ++i)
      if (kp.windows >> i & 1) {
        if (!add_window(i, used))
          return M1Status::ExecutionFailed;
        used |= 1u << i;
      }
    trace.end(x.s, mark);
  }
  if (guard_check(x.s, kp, contract, x.k, h.stats, h.ok) || !exponents())
    return M1Status::ExecutionFailed;
  report();
  if (other) {
    const int mark = trace.begin(x.s, Stage::Native);
    if (save_view(x.s, x.m, x.n, x.C, x.ldc, scalars, other) ||
        (plan.alpha_at
             ? native_dgemm_at(plan.native, x.s, x.ta, x.tb, x.m, x.n, x.k, plan.alpha_at,
                               x.A, x.lda, x.B, x.ldb, plan.beta_at, other, x.m)
             : native_dgemm(plan.native, x.s, x.ta, x.tb, x.m, x.n, x.k, x.alpha, x.A, x.lda,
                            x.B, x.ldb, x.beta, other, x.m)))
      return M1Status::ExecutionFailed;
    trace.end(x.s, mark);
  }
  d.path = DgemmPath::Fixed;
  // The staging buffer gets T; alpha, beta and the old C enter at the commit.
  if (!execute(good, x.m, Epilogue{}) ||
      guard_commit(x.s, x.m, x.n, h.ok, good, other, scalars, x.C, x.ldc) ||
      (plan.fixed_status && cudaMemcpyAsync(plan.fixed_status, h.ok, sizeof(int),
                                            cudaMemcpyDeviceToHost, x.s)))
    return M1Status::ExecutionFailed;
  return M1Status::Ok;
}

// Fixed basis without a contract: scan at the given bit budget.
M1Status Driver::run_basis() {
  if (plan.variant != M1Variant::V0 && plan.variant != M1Variant::V1)
    return M1Status::NotSupported;
  t = find_basis(plan.s);
  if (!t || pa || pb)
    return M1Status::InvalidValue;
  const BitBudget q = plan.qa > 0 && plan.qb > 0
                          ? BitBudget{plan.qa, plan.qb, plan.qa <= 127 && plan.qb <= 127}
                          : plan_bits(*t, x.k);
  if (!q.ok)
    return M1Status::PlanRejected;
  kp = {};
  kp.scheme = Scheme::ModularCRT;
  kp.basis_s = kp.modulus_group = plan.s;
  kp.qa = q.qa;
  kp.qb = q.qb;
  kp.sum_length = x.k;
  kp.variant = plan.variant == M1Variant::V1;
  kp.strassen = plan.strassen == 1 && !kp.variant;
  if (!plan_blocks(desc, 0, &kp, plan.panel_k))
    return M1Status::PlanRejected;
  report();
  if (!allocate())
    return M1Status::AllocFailed;
  auto *d_u = reinterpret_cast<uint32_t *>(base + w.umax_a);
  auto *d_v = reinterpret_cast<uint32_t *>(base + w.umax_b);
  auto *d_fa = reinterpret_cast<uint32_t *>(base + w.flag_a);
  auto *d_fb = reinterpret_cast<uint32_t *>(base + w.flag_b);
  int mark = trace.begin(x.s, Stage::Scan);
  if (scan_matrix(x.s, x.ta, rows_a(), cols_a(), x.A, x.lda, q.qa,
                  {exp_a, base + w.exact_a, d_u, d_fa}) ||
      scan_matrix(x.s, !x.tb, rows_b(), cols_b(), x.B, x.ldb, q.qb,
                  {exp_b, base + w.exact_b, d_v, d_fb}))
    return M1Status::ExecutionFailed;
  trace.end(x.s, mark);
  // Host sync: non-finite flags and L4 certificate. C untouched on failure.
  mark = trace.begin(x.s, Stage::Sync);
  uint32_t hu[4]{}, hv[4]{}, hfa = 0, hfb = 0;
  auto fetch = [&](void *dst, const void *src, size_t bytes) {
    return cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, x.s) == cudaSuccess;
  };
  if (!fetch(hu, d_u, sizeof(hu)) || !fetch(hv, d_v, sizeof(hv)) ||
      !fetch(&hfa, d_fa, 4) || !fetch(&hfb, d_fb, 4) || cudaStreamSynchronize(x.s))
    return M1Status::ExecutionFailed;
  trace.end(x.s, mark);
  if (hfa || hfb)
    return M1Status::NonFinite;
  const Certificate cert = certify(*t, x.k, hu, hv, 4, 64);
  d.stages.u_bits = cert.u_bits;
  d.stages.v_bits = cert.v_bits;
  std::memcpy(kp.chunk, cert.chunk, sizeof(kp.chunk));
  report();
  if (!cert.unique_crt)
    return M1Status::PlanRejected;
  return execute(x.C, x.ldc, make_epilogue(x.alpha, x.beta)) ? M1Status::Ok : M1Status::ExecutionFailed;
}

bool Driver::execute_strassen(double *C, int64_t ldc, const Epilogue &epi) {
  const Halves half = strassen_halves(x.m, x.n, x.k);
  auto *xr = reinterpret_cast<int8_t *>(base + w.planes_a);
  auto *yr = reinterpret_cast<int8_t *>(base + w.planes_b);
  uint8_t *R = base + w.residues, *F = base + w.folded;
  const int group = kp.modulus_group > 0 ? kp.modulus_group : t->s;
  const bool folded = group < t->s;
  for (int l0 = 0; l0 < t->s; l0 += group) {
    const int count = std::min(group, t->s - l0);
    const basis::Table part = strassen::part_of(*t, l0, count);
    int mark = trace.begin(x.s, Stage::Encode);
    if (strassen::encode(x.s, part, false, !x.ta, x.m, x.k, half.m, half.k, x.A, x.lda, exp_a, xr) ||
        strassen::encode(x.s, part, true, x.tb, x.n, x.k, half.n, half.k, x.B, x.ldb, exp_b, yr))
      return false;
    trace.end(x.s, mark);
    mark = trace.begin(x.s, Stage::Modgemm);
    if (strassen::products(x.s, part, kp.chunk + l0, half.m, half.n, half.k, xr, yr, R))
      return false;
    trace.end(x.s, mark);
    if (!folded)
      break;
    mark = trace.begin(x.s, Stage::Crt);
    if (strassen::fold(x.s, *t, l0, count, half.m, half.n, R, F))
      return false;
    trace.end(x.s, mark);
  }
  const int mark = trace.begin(x.s, Stage::Crt);
  if (strassen::crt(x.s, *t, x.m, x.n, half.m, half.n, folded ? F : R, exp_a, exp_b, C, ldc, epi, folded))
    return false;
  trace.end(x.s, mark);
  return true;
}

// Encode, modular GEMM, CRT-E, single RNE, alpha/beta epilogue into C. Physical
// layout as in M1: K-major op(A) planes [(l*mb + i)*kb + h] and K-major op(B)
// planes [(l*nb + j)*kb + h]. All blocks and panels share the exponents, so the
// result does not depend on their sizes.
bool Driver::execute(double *C, int64_t ldc, const Epilogue &epi, const arith::PartialSum *part) {
  t = find_basis(kp.basis_s);
  if (kp.strassen)
    return execute_strassen(C, ldc, epi);
  const int64_t bm = kp.block_m, bn = kp.block_n, bk = kp.block_k;
  const bool v1 = kp.variant == 1, panels = bk < x.k;
  auto *enc_a = reinterpret_cast<int8_t *>(base + w.planes_a);
  auto *enc_b = reinterpret_cast<int8_t *>(base + w.planes_b);
  const int8_t *xr = pa ? pa->planes : enc_a, *yr = pb ? pb->planes : enc_b;
  uint8_t *R = v1 ? nullptr : base + w.residues;
  const int cut_a = kp.outliers ? kp.qa : 0, cut_b = kp.outliers ? kp.qb : 0;
  // The outlier path reads op(A) along i and op(B) along j.
  const double *A_col = x.A, *B_row = x.B;
  int64_t ld_col = x.lda, ld_row = x.ldb;
  if (kp.outliers) {
    auto *copy = reinterpret_cast<double *>(base + w.copies);
    const int mark = trace.begin(x.s, Stage::Encode);
    if (x.ta) {
      if (transpose(x.s, x.k, x.m, x.A, x.lda, copy))
        return false;
      A_col = copy;
      ld_col = x.m;
      copy += x.m * x.k;
    }
    if (!x.tb) {
      if (transpose(x.s, x.k, x.n, x.B, x.ldb, copy))
        return false;
      B_row = copy;
      ld_row = x.n;
    }
    trace.end(x.s, mark);
  }
  auto encode_a = [&](int64_t i0, int64_t mb, int64_t k0, int64_t kb) {
    if (pa)
      return true;
    const int mark = trace.begin(x.s, Stage::Encode);
    if (x.ta ? encode_matrix(x.s, 1, *t, kb, mb, x.A + cm_offset(k0, i0, x.lda), x.lda,
                             exp_a + i0, enc_a, cut_a, kp.qa)
             : encode_matrix_a_rowmajor(x.s, *t, mb, kb, x.A + cm_offset(i0, k0, x.lda),
                                        x.lda, exp_a + i0, enc_a, cut_a, kp.qa))
      return false;
    trace.end(x.s, mark);
    return true;
  };
  auto encode_b = [&](int64_t j0, int64_t nb, int64_t k0, int64_t kb) {
    if (pb)
      return true;
    const int mark = trace.begin(x.s, Stage::Encode);
    if (x.tb ? encode_matrix_a_rowmajor(x.s, *t, nb, kb, x.B + cm_offset(j0, k0, x.ldb),
                                        x.ldb, exp_b + j0, enc_b, cut_b, kp.qb)
             : encode_matrix(x.s, 1, *t, kb, nb, x.B + cm_offset(k0, j0, x.ldb), x.ldb,
                             exp_b + j0, enc_b, cut_b, kp.qb))
      return false;
    trace.end(x.s, mark);
    return true;
  };
  for (int64_t i0 = 0; i0 < x.m; i0 += bm) {
    const int64_t mb = std::min(x.m - i0, bm);
    if (!panels && !encode_a(i0, mb, 0, x.k))
      return false;
    for (int64_t j0 = 0; j0 < x.n; j0 += bn) {
      const int64_t nb = std::min(x.n - j0, bn);
      double *Cb = C + cm_offset(i0, j0, ldc);
      // Without panels a single N block stays encoded.
      if (!panels && (i0 == 0 || bn < x.n) && !encode_b(j0, nb, 0, x.k))
        return false;
      if (v1) {
        const int mark = trace.begin(x.s, Stage::Modgemm);
        FusedConfig cfg{64, 32, 64, 3, {}};
        std::memcpy(cfg.chunk, kp.chunk, sizeof(kp.chunk));
        if (fused_v1(x.s, cfg, *t, mb, nb, x.k, xr, yr, exp_a + i0, exp_b + j0, Cb, ldc, epi))
          return false;
        trace.end(x.s, mark);
        continue;
      }
      for (int64_t k0 = 0; k0 < x.k; k0 += bk) {
        const int64_t kb = std::min(x.k - k0, bk);
        if (panels && (!encode_a(i0, mb, k0, kb) || !encode_b(j0, nb, k0, kb)))
          return false;
        const int mark = trace.begin(x.s, Stage::Modgemm);
        uint8_t *out = k0 ? base + w.panel : R;
        if (modgemm_tn_batched(x.s, t->s, t->moduli, kp.chunk, mb, nb, kb, xr, yr, out, mb) ||
            (k0 && add_residues(x.s, *t, mb * nb, out, R)))
          return false;
        trace.end(x.s, mark);
      }
      const int mark = trace.begin(x.s, Stage::Crt);
      arith::PartialSum block;
      if (part) {
        block = *part;
        block.sum += i0 + j0 * part->ld;
      }
      const arith::PartialSum *const to = part ? &block : nullptr;
      auto from = [](OutlierList o, int64_t v) {
        return OutlierList{o.index + v * kOutliers, o.value + v * kOutliers};
      };
      if (kp.outliers
              ? outlier_pack(x.s, *t, mb, nb, R, exp_a + i0, exp_b + j0, kp.qa, kp.outliers,
                             from(list_a, i0), from(list_b, j0), A_col + i0, ld_col,
                             B_row + j0, ld_row, Cb, ldc, epi, to)
              : crt_pack(x.s, *t, mb, nb, R, exp_a + i0, exp_b + j0, Cb, ldc, epi, to))
        return false;
      trace.end(x.s, mark);
    }
  }
  return true;
}

} // namespace

bool fixed_workspace(const KernelPlan &p, const ProblemDesc &d, bool native, size_t *head,
                     size_t *body) {
  Head h;
  GemmLayout w;
  int64_t copy;
  if (!plan_layout(p, d, &w) || d.m > INT32_MAX || d.n > INT32_MAX || d.k > INT32_MAX ||
      !mul_nonneg(d.m, d.n, &copy) || copy > INT64_MAX / 64)
    return false;
  const int64_t scratch = p.windows ? product_scratch_bytes(d.m, d.n, d.k) : error_sample_bytes(d.m, d.n, d.k);
  if (!scratch)
    return false;
  *head = map_head(d, p.outliers != 0, nullptr, &h, false, false, p.cs_scaling != 0);
  // Staging buffers behind everything that is overwritten while they are live.
  *body = ((size_t(std::max(w.bytes, scratch)) + 255) & ~size_t(255)) +
          ((size_t(copy) * 8 + 255) & ~size_t(255)) * (native ? 2 : 1);
  return true;
}

int dgemm(cudaStream_t s, const DgemmPlan &plan, char transa, char transb,
          int64_t m, int64_t n, int64_t k, double alpha, const double *A,
          int64_t lda, const double *B, int64_t ldb, double beta, double *C,
          int64_t ldc, DgemmDiag *diag, M1Workspace *ws) {
  DgemmDiag local{};
  CallTrace own;
  CallTrace &trace = plan.trace ? *plan.trace : own;
  const bool graph = capturing(s);
  trace.reset(!graph && (plan.trace || diag));
  auto fail = [&](int arg) {
    local.bad_arg = arg;
    if (diag)
      *diag = local;
    return int(M1Status::InvalidValue);
  };
  auto finish = [&](M1Status st) {
    if (diag) {
      float ms[int(Stage::Count)];
      if (!plan.trace && !graph && trace.resolve(ms)) {
        local.stages.scan_ms = ms[int(Stage::Scan)];
        local.stages.sync_ms = ms[int(Stage::Sync)];
        local.product_ms = ms[int(Stage::Product)];
        local.stages.encode_ms = ms[int(Stage::Encode)];
        local.stages.modgemm_ms = ms[int(Stage::Modgemm)];
        local.stages.crt_pack_ms = ms[int(Stage::Crt)];
        local.stages.total_ms = ms[int(Stage::Total)];
      }
      *diag = local;
    }
    return int(st);
  };
  if (plan.prep_a)
    A = plan.prep_a->X, lda = plan.prep_a->ld;
  if (plan.prep_b)
    B = plan.prep_b->X, ldb = plan.prep_b->ld;

  // 1. Argument checks in reference-DGEMM (xerbla) order.
  int ta = parse_op(transa), tb = parse_op(transb);
  if (ta < 0)
    return fail(1);
  if (tb < 0)
    return fail(2);
  if (m < 0)
    return fail(3);
  if (n < 0)
    return fail(4);
  if (k < 0)
    return fail(5);
  // Before lda and ldb, which come from the prepared operands.
  auto fits = [](const Prepared *p, int role, int trans, int64_t count, int64_t len) {
    int device = -1;
    return !p || (p->role == role && p->trans == trans && p->count == count &&
                  p->k == len && !cudaGetDevice(&device) && device == p->device);
  };
  if (!fits(plan.prep_a, 0, ta, m, k))
    return fail(7);
  if (!fits(plan.prep_b, 1, tb, n, k))
    return fail(9);
  int64_t rows_a = ta ? k : m, cols_a = ta ? m : k;
  int64_t rows_b = tb ? n : k, cols_b = tb ? k : n;
  if (plan.complex) { // as stored
    cols_a /= 2;
    if (tb)
      rows_b *= 2, cols_b /= 2;
  }
  if (lda < (rows_a > 1 ? rows_a : 1))
    return fail(8);
  if (ldb < (rows_b > 1 ? rows_b : 1))
    return fail(10);
  if (ldc < (m > 1 ? m : 1))
    return fail(13);

  // 2. Degenerate shapes and alpha == 0: never touch A/B. Scalars in device memory
  // are unknown here.
  const bool at = plan.alpha_at || plan.beta_at;
  if (at && (!plan.fixed || !plan.alpha_at || !plan.beta_at))
    return fail(plan.alpha_at ? 11 : 6);
  if (at)
    alpha = beta = NAN; // equal to nothing
  if (m == 0 || n == 0 || ((alpha == 0.0 || k == 0) && beta == 1.0)) {
    local.path = DgemmPath::QuickReturn;
    return finish(M1Status::Ok);
  }
  if (!C)
    return fail(12);
  int64_t span_c = 0;
  if (!cm_span(m, n, ldc, &span_c))
    return fail(13);
  DeviceCaps caps;
  if (!current_caps(&caps))
    return finish(M1Status::ExecutionFailed);
  const bool foreign = plan.contract && !arch_supported(caps);
  if (alpha == 0.0 || k == 0) {
    if (foreign) {
      if (!plan.native)
        return finish(M1Status::NotSupported);
      local.path = DgemmPath::BetaOnly;
      return finish(native_dgemm(plan.native, s, ta, tb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc)
                        ? M1Status::ExecutionFailed
                        : M1Status::Ok);
    }
    local.path = DgemmPath::BetaOnly;
    int rc = at ? scale_view(s, m, n, {alpha, beta, plan.alpha_at, plan.beta_at}, C, ldc)
                : scale_c(s, m, n, beta, C, ldc);
    if (rc)
      return finish(M1Status(rc));
    return finish(M1Status::Ok);
  }
  if (!A)
    return fail(7);
  if (!B)
    return fail(9);
  int64_t span_a = 0, span_b = 0;
  if (!cm_span(rows_a, cols_a, lda, &span_a))
    return fail(8);
  if (!cm_span(rows_b, cols_b, ldb, &span_b))
    return fail(10);
  if (plan.panel_k < 0 || plan.panel_k % 128 || plan.scaled_k < -1 ||
      (plan.scaled_k > 0 && plan.scaled_k % 128) || (plan.fixed && !plan.contract) ||
      (plan.complex && (!plan.contract || plan.fixed || plan.prep_a || plan.prep_b)))
    return finish(M1Status::InvalidValue);
  // Everything but a FixedPlan with preallocated memory synchronizes the host.
  if (graph && (!plan.fixed || !ws))
    return finish(M1Status::NotSupported);
  local.path = DgemmPath::Emulated;

  M1Workspace temp;
  M1Workspace &active = ws ? *ws : temp;
  const bool frozen = active.frozen;
  active.frozen |= graph;
  const int total = trace.begin(s, Stage::Total);
  Driver run{{s, ta, tb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc},
             plan, local, active, trace};
  M1Status rc = foreign         ? run.refuse(RejectReason::UnsupportedArch)
                : plan.fixed    ? run.run_fixed()
                : plan.contract ? run.run_sync()
                                : run.run_basis();
  active.frozen = frozen;
  if (rc == M1Status::Ok)
    trace.end(s, total);
  return finish(rc);
}

} // namespace residuum::blas
