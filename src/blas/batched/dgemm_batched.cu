#include "dgemm_batched.h"
#include "arithmetic/crt/crt_e.h"
#include "arithmetic/rounding/binary64.h"
#include "arithmetic/rounding/epilogue.h"
#include "blas/gemm/layout.h"
#include "dispatcher/features/product_stats.h"
#include "dispatcher/features/scan_stats.h"
#include "kernels/common/current_caps.h"
#include "kernels/sm120/encode/encode.h"
#include "kernels/sm120/int8_gemm/modgemm.h"
#include <algorithm>
#include <cstring>
#include <vector>
namespace residuum::blas {
namespace {
using namespace residuum::arith;
using namespace residuum::dispatch;
using runtime::CallTrace;
using runtime::Stage;
constexpr int kThreads = 256;

// P[(b * count + v) * k + h] = element h of vector v of member first + b. Vectors
// are contiguous in the stored matrix if `contiguous`.
__global__ void pack_kernel(MembersIn X, int64_t first, int64_t members, int64_t count,
                            int64_t k, int64_t ld, bool contiguous, double *__restrict__ P) {
  const int64_t e = int64_t(blockIdx.x) * kThreads + threadIdx.x;
  if (e >= members * count * k)
    return;
  const int64_t vec = e / k, h = e - vec * k, b = vec / count, v = vec - b * count;
  P[e] = X.at(first + b)[contiguous ? h + v * ld : v + h * ld];
}
// As crt_pack; column j of member b is column b * n + j of the residue planes.
template <int N, int Mode>
__global__ void crt_kernel(basis::Table t, CrtQuotient quot, int64_t m, int64_t n,
                           int64_t first, int64_t members, const uint8_t *__restrict__ R,
                           const int32_t *__restrict__ a, const int32_t *__restrict__ b,
                           MembersOut C, int64_t ldc, Epilogue epi) {
  const int64_t e = int64_t(blockIdx.x) * kThreads + threadIdx.x, plane = members * n * m;
  if (e >= plane)
    return;
  const int64_t col = e / m, i = e - col * m, who = col / n, j = col - who * n;
  WideUint<N> sum{};
  for (int l = 0; l < t.s; ++l)
    mul_add_small(sum, t.weights[l], R[l * plane + e]);
  const bool neg = center(sum, t.P, quot);
  const uint64_t bits = pack_limbs(sum.limb, neg, a[who * m + i] + b[col]);
  auto *dst = reinterpret_cast<uint64_t *>(C.at(first + who)) + i + j * ldc;
  *dst = epilogue_apply<Mode>(epi, bits, Mode == 2 ? *dst : 0);
}
__global__ void scale_kernel(int64_t m, int64_t n, int64_t batch, double beta, MembersOut C,
                             int64_t ldc) {
  const int64_t e = int64_t(blockIdx.x) * kThreads + threadIdx.x;
  if (e >= m * n * batch)
    return;
  const int64_t col = e / m, i = e - col * m, who = col / n;
  double *dst = C.at(who) + i + (col - who * n) * ldc;
  *dst = beta == 0 ? 0.0 : __dmul_rn(beta, *dst);
}
bool blocks_for(int64_t elements, unsigned *out) {
  const int64_t g = (elements + kThreads - 1) / kThreads;
  *out = unsigned(g);
  return g > 0 && g <= INT32_MAX;
}
bool launched() { return cudaGetLastError() == cudaSuccess; }
bool pack(cudaStream_t s, const MembersIn &X, int64_t first, int64_t members, int64_t count,
          int64_t k, int64_t ld, bool contiguous, double *P) {
  unsigned g;
  if (!blocks_for(members * count * k, &g))
    return false;
  pack_kernel<<<g, kThreads, 0, s>>>(X, first, members, count, k, ld, contiguous, P);
  return launched();
}
template <int N>
bool crt(cudaStream_t s, const basis::Table &t, int64_t m, int64_t n, int64_t first,
         int64_t members, const uint8_t *R, const int32_t *a, const int32_t *b,
         const MembersOut &C, int64_t ldc, const Epilogue &epi) {
  unsigned g;
  if (!blocks_for(members * m * n, &g))
    return false;
  auto go = [&](auto kernel) {
    kernel<<<g, kThreads, 0, s>>>(t, crt_quotient(t), m, n, first, members, R, a, b, C, ldc,
                                  epi);
    return launched();
  };
  return epi.mode == 0   ? go(crt_kernel<N, 0>)
         : epi.mode == 1 ? go(crt_kernel<N, 1>)
                         : go(crt_kernel<N, 2>);
}

int parse(char c) {
  return c == 'N' || c == 'n' ? 0 : c == 'T' || c == 't' || c == 'C' || c == 'c' ? 1 : -1;
}
int64_t align(int64_t x) { return (x + 255) & ~int64_t(255); }

struct Batch {
  cudaStream_t s;
  const BatchedArgs &x;
  int ta, tb;
  M1Workspace &ws;
  CallTrace &trace;
  DgemmDiag &d;

  // Packed operands of a part of the batch start the workspace in both phases.
  int64_t packed(int64_t members) const {
    return align(members * x.m * x.k * 8) + align(members * x.n * x.k * 8);
  }
  int64_t statistics_bytes(int64_t members, bool windows) const {
    const int64_t w = windows ? product_scratch_bytes(x.m, x.n, x.k, int(members)) : 0;
    return windows && !w ? 0 : packed(members) + w;
  }
  int64_t execute_bytes(int64_t members, int s_) const {
    return packed(members) + align(members * x.m * 4) + align(members * x.n * 4) +
           align(s_ * members * x.m * x.k) + align(s_ * members * x.n * x.k) +
           align(s_ * members * x.m * x.n);
  }
  double *pack_a() const { return static_cast<double *>(ws.ptr); }
  double *pack_b(int64_t members) const {
    return pack_a() + align(members * x.m * x.k * 8) / 8;
  }
  // Vectors of a part: one matrix with a vector per column. The members themselves if they
  // follow each other without a gap and store a vector contiguously, else the packed copy.
  struct Vectors {
    const double *x;
    int64_t ld;
  };
  bool direct_a() const { return ta && !x.A.list && x.A.stride == x.lda * x.m; }
  bool direct_b() const { return !tb && !x.B.list && x.B.stride == x.ldb * x.n; }
  Vectors part_a(int64_t first) const {
    return direct_a() ? Vectors{x.A.base + first * x.A.stride, x.lda} : Vectors{pack_a(), x.k};
  }
  Vectors part_b(int64_t first, int64_t members) const {
    return direct_b() ? Vectors{x.B.base + first * x.B.stride, x.ldb} : Vectors{pack_b(members), x.k};
  }
  bool pack_part(int64_t first, int64_t members) const {
    return (direct_a() || pack(s, x.A, first, members, x.m, x.k, x.lda, ta != 0, pack_a())) &&
           (direct_b() || pack(s, x.B, first, members, x.n, x.k, x.ldb, tb == 0, pack_b(members)));
  }
  // Largest part, at most `members`, whose bytes(part) fit the limit and the device.
  template <class F> int64_t fit(int64_t members, uint64_t limit, F &&bytes) const {
    for (;; members = (members + 1) / 2) {
      const int64_t need = bytes(members);
      if (need > 0 && (!limit || uint64_t(need) <= limit) && !ws.ensure(size_t(need)))
        return members;
      if (members == 1)
        return 0;
    }
  }
};

void merge(ProductStats &a, const ProductStats &b) {
  a.need0_a = std::max(a.need0_a, b.need0_a);
  a.need0_b = std::max(a.need0_b, b.need0_b);
  a.g_min = std::min(a.g_min, b.g_min);
  a.ratio_a = std::max(a.ratio_a, b.ratio_a);
  a.ratio_b = std::max(a.ratio_b, b.ratio_b);
  a.zero_pairs += b.zero_pairs;
}

M1Status run(Batch &q, const Contract &asked, NativeBlas *native, const Tuning *tuning) {
  const Contract c = proved(asked);
  const BatchedArgs &x = q.x;
  cudaStream_t s = q.s;
  KernelPlan kp{};
  auto fallback = [&](RejectReason why) {
    kp = {};
    kp.scheme = Scheme::Native;
    kp.fallback_reason = why;
    q.d.kernel_plan = kp;
    if (!native)
      return why == RejectReason::NonFinite ? M1Status::NonFinite : M1Status::PlanRejected;
    q.d.path = DgemmPath::Native;
    const int mark = q.trace.begin(s, Stage::Native);
    if (x.C.list ? native_dgemm_batched(native, s, q.ta, q.tb, x.m, x.n, x.k, x.alpha,
                                        x.A.list, x.lda, x.B.list, x.ldb, x.beta, x.C.list,
                                        x.ldc, x.batch)
                 : native_dgemm_strided(native, s, q.ta, q.tb, x.m, x.n, x.k, x.alpha, x.A.base,
                                        x.lda, x.A.stride, x.B.base, x.ldb, x.B.stride, x.beta,
                                        x.C.base, x.ldc, x.C.stride, x.batch))
      return M1Status::ExecutionFailed;
    q.trace.end(s, mark);
    return M1Status::Ok;
  };
  if (x.m > INT32_MAX || x.n > INT32_MAX || x.k > INT32_MAX || x.batch > INT32_MAX)
    return M1Status::NotSupported;
  DeviceCaps caps;
  if (!current_caps(&caps))
    return M1Status::ExecutionFailed;
  if (!arch_supported(caps))
    return fallback(RejectReason::UnsupportedArch);
  int64_t mk, nk, mn, all;
  if (!mul_nonneg(x.m, x.k, &mk) || !mul_nonneg(x.n, x.k, &nk) || !mul_nonneg(x.m, x.n, &mn) ||
      !mul_nonneg(std::max({mk, nk, mn}), x.batch, &all) || all > INT64_MAX / 1024)
    return M1Status::NotSupported;
  if (tuning && native && small_problem(*tuning, {x.m, x.n, x.k, q.ta, q.tb}, c, x.batch))
    return fallback(RejectReason::SmallProblem);

  // One launch covers at most 65535 / 24 members, and as many vectors as an int counts.
  const int64_t most = std::max<int64_t>(
      1, std::min({x.batch, int64_t(65535 / basis::kMaxModuli),
                   (INT32_MAX / basis::kMaxModuli) / (std::max(x.m, x.n) + 256)}));
  const bool compat = c.accuracy == Accuracy::NativeCompat;
  int64_t part = q.fit(most, c.workspace_limit,
                       [&](int64_t b) { return q.statistics_bytes(b, compat); });
  if (!part)
    return fallback(RejectReason::Workspace);
  const int64_t parts = (x.batch + part - 1) / part;

  // Phase 1: statistics of every member, one plan.
  const size_t stats_bytes = size_t(align(parts * int64_t(sizeof(ProblemStats))));
  const size_t norm_bytes = size_t(x.batch) * size_t(x.m + x.n) * sizeof(VecNorm);
  q.d.head_bytes = stats_bytes + norm_bytes;
  if (q.ws.ensure_head(stats_bytes + norm_bytes))
    return M1Status::AllocFailed;
  auto *d_stats = static_cast<ProblemStats *>(q.ws.head);
  auto *norm_a = reinterpret_cast<VecNorm *>(static_cast<uint8_t *>(q.ws.head) + stats_bytes);
  auto *norm_b = norm_a + x.batch * x.m;
  std::vector<ProblemStats> h(static_cast<size_t>(parts));
  auto read = [&] {
    if (cudaMemcpyAsync(h.data(), d_stats, h.size() * sizeof(ProblemStats),
                        cudaMemcpyDeviceToHost, s) ||
        cudaStreamSynchronize(s))
      return false;
    q.d.stats = h[0];
    for (size_t i = 1; i < h.size(); ++i) {
      side_merge(q.d.stats.a, h[i].a);
      side_merge(q.d.stats.b, h[i].b);
      if (q.d.stats.product.windows)
        merge(q.d.stats.product, h[i].product);
    }
    return true;
  };
  auto each = [&](auto &&f) {
    for (int64_t p = 0; p < parts; ++p)
      if (!f(p, p * part, std::min(part, x.batch - p * part)))
        return false;
    return true;
  };
  int mark = q.trace.begin(s, Stage::Scan);
  if (cudaMemsetAsync(d_stats, 0, h.size() * sizeof(ProblemStats), s) ||
      !each([&](int64_t p, int64_t first, int64_t members) {
        const auto A = q.part_a(first), B = q.part_b(first, members);
        const SideScan sides[2] = {
            {1, x.k, members * x.m, A.x, A.ld, norm_a + first * x.m, &d_stats[p].a},
            {1, x.k, members * x.n, B.x, B.ld, norm_b + first * x.n, &d_stats[p].b}};
        return q.pack_part(first, members) && !scan_sides(s, sides, 2, nullptr);
      }))
    return M1Status::ExecutionFailed;
  q.trace.end(s, mark);
  mark = q.trace.begin(s, Stage::Sync);
  if (!read())
    return M1Status::ExecutionFailed;
  q.trace.end(s, mark);
  const ProblemDesc desc{x.m, x.n, x.k, q.ta, q.tb};
  Contract want = c;
  want.workspace_limit = 0; // blocks are chosen here, per member
  if (plan_select(desc, want, q.d.stats, caps, &kp))
    return M1Status::InvalidValue;
  if (product_stats_useful(desc, want, q.d.stats, kp)) {
    mark = q.trace.begin(s, Stage::Product);
    const int first_try = first_window(q.d.stats.a, q.d.stats.b, x.k);
    auto window = [&](int64_t p, int64_t first, int64_t members, int w, uint32_t used) {
      auto *scratch = reinterpret_cast<uint8_t *>(q.pack_a()) + q.packed(members);
      const auto A = q.part_a(first), B = q.part_b(first, members);
      return !scan_product_stats(s, 1, 0, x.m, x.n, x.k, A.x, A.ld, B.x, B.ld, norm_a + first * x.m, norm_b + first * x.n, w, used,
                                 scratch, &d_stats[p].product, int(members));
    };
    if (parts == 1) {
      uint32_t used = 0;
      for (int i = 0; i < kMaxWindows; ++i) {
        const int w = (first_try + i) % kMaxWindows;
        if (!window(0, 0, x.batch, w, used) || !read() ||
            plan_select(desc, want, q.d.stats, caps, &kp))
          return M1Status::ExecutionFailed;
        if (kp.fallback_reason != RejectReason::PBasisExhausted)
          break;
        used |= 1u << w;
      }
    } else if (!each([&](int64_t p, int64_t first, int64_t members) {
                 // The codes do not outlive the part, so every window is used at once.
                 if (!q.pack_part(first, members))
                   return false;
                 for (int w = 0; w < kMaxWindows; ++w)
                   if (!window(p, first, members, w, (1u << w) - 1))
                     return false;
                 return true;
               }) ||
               !read() || plan_select(desc, want, q.d.stats, caps, &kp)) {
      return M1Status::ExecutionFailed;
    }
    q.trace.end(s, mark);
  }
  if (kp.scheme != Scheme::ModularCRT)
    return fallback(kp.fallback_reason);

  // Phase 2. The packed operands of phase 1 are reused if they are all still there.
  // A regrown workspace has lost them even if it came back at the same address.
  const size_t before = q.ws.capacity;
  const int64_t phase1 = part;
  part = q.fit(most, c.workspace_limit,
               [&](int64_t b) { return q.execute_bytes(b, kp.basis_s); });
  if (!part)
    return fallback(RejectReason::Workspace);
  const bool keep = q.ws.capacity == before && part >= x.batch && phase1 >= x.batch;
  kp.strassen = 0;
  kp.block_m = x.m, kp.block_n = x.n, kp.block_k = x.k;
  kp.workspace_bytes = uint64_t(q.execute_bytes(part, kp.basis_s));
  q.d.kernel_plan = kp;
  q.d.stages.workspace_bytes = size_t(kp.workspace_bytes);
  q.d.stages.qa = kp.qa;
  q.d.stages.qb = kp.qb;
  const basis::Table &t = *find_basis(kp.basis_s);
  const Epilogue epi = make_epilogue(x.alpha, x.beta);
  for (int64_t first = 0; first < x.batch; first += part) {
    const int64_t members = std::min(part, x.batch - first);
    const int64_t rows = members * x.m, cols = members * x.n;
    auto *at = static_cast<uint8_t *>(q.ws.ptr) + q.packed(members);
    auto take = [&](int64_t bytes) {
      uint8_t *p = at;
      at += align(bytes);
      return p;
    };
    auto *ea = reinterpret_cast<int32_t *>(take(rows * 4));
    auto *eb = reinterpret_cast<int32_t *>(take(cols * 4));
    auto *xr = reinterpret_cast<int8_t *>(take(t.s * rows * x.k));
    auto *yr = reinterpret_cast<int8_t *>(take(t.s * cols * x.k));
    uint8_t *R = take(t.s * rows * x.n);
    const auto A = q.part_a(first), B = q.part_b(first, members);
    mark = q.trace.begin(s, Stage::Encode);
    if ((!keep && !q.pack_part(first, members)) ||
        vector_exponents(s, rows, norm_a + first * x.m, kp.qa, ea) ||
        vector_exponents(s, cols, norm_b + first * x.n, kp.qb, eb) ||
        sm120::encode_matrix(s, 1, t, x.k, rows, A.x, A.ld, ea, xr, 0, kp.qa) ||
        sm120::encode_matrix(s, 1, t, x.k, cols, B.x, B.ld, eb, yr, 0, kp.qb))
      return M1Status::ExecutionFailed;
    q.trace.end(s, mark);
    mark = q.trace.begin(s, Stage::Modgemm);
    if (sm120::modgemm_tn_batched(s, t.s, t.moduli, kp.chunk, x.m, x.n, x.k, xr, yr, R, x.m,
                                  int(members)))
      return M1Status::ExecutionFailed;
    q.trace.end(s, mark);
    mark = q.trace.begin(s, Stage::Crt);
    bool ok = false;
    [&]<int... I>(std::integer_sequence<int, I...>) {
      ((t.crt_e_limbs == I + 1
            ? void(ok = crt<I + 1>(s, t, x.m, x.n, first, members, R, ea, eb, x.C, x.ldc, epi))
            : void()),
       ...);
    }(std::make_integer_sequence<int, basis::kMaxLimbs>{});
    if (!ok)
      return M1Status::ExecutionFailed;
    q.trace.end(s, mark);
  }
  return M1Status::Ok;
}
} // namespace

int dgemm_batched(cudaStream_t s, const Contract &c, NativeBlas *native, const BatchedArgs &x,
                  DgemmDiag *diag, M1Workspace *ws, CallTrace *trace, const Tuning *tuning) {
  DgemmDiag d{};
  CallTrace own;
  CallTrace &tr = trace ? *trace : own;
  tr.reset(trace != nullptr); // also for calls that return early: no times of the last one
  auto finish = [&](M1Status st, int arg = 0) {
    d.bad_arg = arg;
    if (diag)
      *diag = d;
    return int(st);
  };
  auto fail = [&](int arg) { return finish(M1Status::InvalidValue, arg); };
  const int ta = parse(x.transa), tb = parse(x.transb);
  if (ta < 0)
    return fail(1);
  if (tb < 0)
    return fail(2);
  if (x.m < 0)
    return fail(3);
  if (x.n < 0)
    return fail(4);
  if (x.k < 0)
    return fail(5);
  const auto least = [](int64_t r) { return std::max<int64_t>(r, 1); };
  if (x.lda < least(ta ? x.k : x.m))
    return fail(8);
  if (x.ldb < least(tb ? x.n : x.k))
    return fail(10);
  if (x.ldc < least(x.m))
    return fail(13);
  if (x.batch < 0)
    return fail(14);
  d.path = DgemmPath::QuickReturn;
  if (!x.m || !x.n || !x.batch || ((x.alpha == 0 || !x.k) && x.beta == 1))
    return finish(M1Status::Ok);
  if (!x.C.base && !x.C.list)
    return fail(12);
  int64_t span = 0, total;
  if (!cm_span(x.m, x.n, x.ldc, &span))
    return fail(13);
  // Members of C must not overlap; A and B may be shared by members.
  if (!x.C.list && x.batch > 1 && x.C.stride < span)
    return fail(15);
  if (x.A.stride < 0 || x.B.stride < 0)
    return fail(15);
  cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(s, &capture))
    return finish(M1Status::ExecutionFailed);
  DeviceCaps caps;
  if (!current_caps(&caps))
    return finish(M1Status::ExecutionFailed);
  // Without device code native DGEMM does this case as well, in run().
  if ((x.alpha == 0 || !x.k) && arch_supported(caps)) {
    d.path = DgemmPath::BetaOnly;
    unsigned g;
    if (!mul_nonneg(x.m, x.n, &total) || !mul_nonneg(total, x.batch, &total) ||
        !blocks_for(total, &g))
      return finish(M1Status::NotSupported);
    scale_kernel<<<g, kThreads, 0, s>>>(x.m, x.n, x.batch, x.beta, x.C, x.ldc);
    return finish(launched() ? M1Status::Ok : M1Status::ExecutionFailed);
  }
  if (capture != cudaStreamCaptureStatusNone)
    return finish(M1Status::NotSupported); // waits for the statistics
  const bool reads = x.alpha != 0 && x.k;
  if (reads && !x.A.base && !x.A.list)
    return fail(7);
  if (reads && !x.B.base && !x.B.list)
    return fail(9);
  if ((x.A.list != nullptr) != (x.C.list != nullptr) ||
      (x.B.list != nullptr) != (x.C.list != nullptr))
    return finish(M1Status::InvalidValue);
  d.path = DgemmPath::Emulated;
  M1Workspace temp;
  Batch q{s, x, ta, tb, ws ? *ws : temp, tr, d};
  const int mark = tr.begin(s, Stage::Total);
  const M1Status rc = run(q, c, native, tuning);
  if (rc == M1Status::Ok)
    tr.end(s, mark);
  return finish(rc);
}
} // namespace residuum::blas
