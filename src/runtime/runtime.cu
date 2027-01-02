#include "runtime.h"
#include "arithmetic/bounds/plan_bits.h"
#include "blas/complex/expand.h"
#include "dispatcher/features/product_stats.h"
#include "dispatcher/features/scan_stats.h"
#include "kernels/common/current_caps.h"
#include "kernels/sm120/encode/encode.h"
#include <atomic>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <residuum/version.h>
namespace residuum::runtime {
using namespace residuum::dispatch;
using blas::DgemmDiag;
using blas::DgemmPath;
using blas::DgemmPlan;
using blas::M1Status;
using blas::M1Workspace;
namespace {
struct Slot { // workspace and records of one call in flight
  M1Workspace ws;
  M1Workspace real_form; // zgemm: operands of the real product, if they are needed
  M1Workspace result;    // zgemm: T, if alpha or beta is not real
  CallTrace trace;
  CallTrace outer; // zgemm: what lies around the real product
  cudaEvent_t done = nullptr;
  cudaStream_t stream = nullptr;
  bool used = false;
  bool reserved = false, captured = false; // memory for a graph / owned by one
  int *proved = nullptr;                   // pinned
  ~Slot() {
    if (done)
      cudaEventDestroy(done);
    if (proved)
      cudaFreeHost(proved);
  }
};
int status(M1Status s) { return int(s); }
bool capturing(cudaStream_t s) {
  cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
  return cudaStreamIsCapturing(s, &st) == cudaSuccess && st != cudaStreamCaptureStatusNone;
}
} // namespace

struct Handle {
  int device = 0;
  NativeBlas *native = nullptr;
  PlanCache cache;
  BoundCache bounds;
  std::unique_ptr<Tuning> tuning;
  std::vector<std::unique_ptr<Slot>> pool;
  Slot *last = nullptr;
  DgemmDiag call{};
  bool called = false;
  bool complex = false; // the last call was zgemm
  Budget budget = Budget::Performance;
  void limit(DgemmPlan *p) const {
    p->most_block = budget == Budget::Balanced ? 8192 : budget == Budget::Background ? 4096 : 0;
    p->most_k = budget == Budget::Background ? 16384 : 0;
  }

  Slot *add() {
    auto slot = std::make_unique<Slot>();
    if (cudaEventCreateWithFlags(&slot->done, cudaEventDisableTiming) ||
        cudaMallocHost(&slot->proved, sizeof(int)))
      return nullptr;
    *slot->proved = 0;
    Slot *me = slot.get();
    // Out of memory: take back what other finished calls left behind.
    me->ws.reclaim = [this, me] {
      for (auto &o : pool)
        if (o.get() != me && !o->reserved &&
            (o->ws.ptr || o->ws.head || o->real_form.ptr || o->result.ptr)) {
          if (o->used)
            cudaEventSynchronize(o->done);
          for (M1Workspace *w : {&o->ws, &o->real_form, &o->result}) {
            cudaFree(w->ptr);
            cudaFree(w->head);
            w->ptr = w->head = nullptr;
            w->capacity = w->head_capacity = 0;
          }
        }
    };
    me->real_form.reclaim = me->result.reclaim = me->ws.reclaim;
    pool.push_back(std::move(slot));
    return me;
  }
  // The slot of this stream (its calls are ordered), else a finished one, else a
  // new one. Its last event is waited for on the stream in any case: a destroyed
  // stream may have left its address to a new one.
  Slot *acquire(cudaStream_t s) {
    Slot *pick = nullptr;
    for (auto &o : pool)
      if (!o->reserved && o->used && o->stream == s)
        pick = o.get();
    for (auto &o : pool)
      if (!pick && !o->reserved && (!o->used || cudaEventQuery(o->done) == cudaSuccess))
        pick = o.get();
    if (!pick)
      pick = add();
    if (pick && pick->used && cudaStreamWaitEvent(s, pick->done))
      return nullptr;
    return pick;
  }
  Slot *acquire_reserved(size_t head, size_t body) {
    for (auto &o : pool)
      if (o->reserved && !o->captured && o->ws.head_capacity >= head &&
          o->ws.capacity >= body)
        return o.get();
    return nullptr;
  }
};

int create(Handle **out) {
  if (!out)
    return status(M1Status::InvalidValue);
  *out = nullptr;
  std::unique_ptr<Handle> h(new (std::nothrow) Handle);
  if (!h || cudaGetDevice(&h->device) || native_create(&h->native, h->device))
    return status(M1Status::ExecutionFailed);
  *out = h.release();
  return 0;
}

int set_budget(Handle *h, Budget b) {
  if (!h || b < Budget::Performance || b > Budget::Background)
    return status(M1Status::InvalidValue);
  h->budget = b;
  return 0;
}

int destroy(Handle *h) {
  if (!h)
    return 0;
  int rc = 0;
  for (auto &o : h->pool)
    if (o->used && !o->captured && cudaEventSynchronize(o->done))
      rc = status(M1Status::ExecutionFailed);
  // cuBLAS may still own device memory of calls in flight; they are done now.
  if (native_destroy(h->native))
    rc = status(M1Status::ExecutionFailed);
  delete h;
  return rc;
}

int load_tuning(Handle *h, const char *path) {
  if (!h)
    return status(M1Status::InvalidValue);
  h->tuning.reset();
  if (!path)
    return 0;
  auto t = std::make_unique<Tuning>();
  cudaDeviceProp gpu;
  char version[64];
  std::snprintf(version, sizeof version, "%d.%d.%d", RESIDUUM_VERSION_MAJOR,
                RESIDUUM_VERSION_MINOR, RESIDUUM_VERSION_PATCH);
  if (tuning_load(path, t.get()))
    return status(M1Status::InvalidValue);
  if (cudaGetDeviceProperties(&gpu, h->device))
    return status(M1Status::ExecutionFailed);
  if (t->device != gpu.name || t->version != version)
    return status(M1Status::NotSupported);
  h->tuning = std::move(t);
  return 0;
}

static bool wait_ready(cudaStream_t s, const Prepared *p) {
  return !p || cudaStreamWaitEvent(s, p->ready) == cudaSuccess;
}
// Makes room for note_use(). It may throw, so it comes before anything is enqueued.
static bool will_use(cudaStream_t s, const Prepared *p) {
  if (!p)
    return true;
  std::lock_guard guard(p->lock);
  for (auto &u : p->uses)
    if (u.first == s)
      return true;
  p->uses.push_back({s, nullptr});
  if (!cudaEventCreateWithFlags(&p->uses.back().second, cudaEventDisableTiming))
    return true;
  p->uses.pop_back();
  return false;
}
static bool note_use(cudaStream_t s, const Prepared *p) {
  if (!p)
    return true;
  std::lock_guard guard(p->lock);
  for (auto &u : p->uses)
    if (u.first == s) // also covers a new stream at the address of a finished one
      return !cudaStreamWaitEvent(s, u.second) && !cudaEventRecord(u.second, s);
  return false;
}
// The slot and the prepared operands are busy until what the call enqueued is done. Also if the
// call throws: another stream would take the workspace otherwise.
namespace {
struct InFlight {
  Slot *slot;
  cudaStream_t s;
  const Prepared *a = nullptr, *b = nullptr;
  bool open = true;
  InFlight(Slot *slot, cudaStream_t s, const Prepared *a = nullptr, const Prepared *b = nullptr)
      : slot(slot), s(s), a(a), b(b) {
    slot->stream = s;
    slot->used = true;
  }
  InFlight(const InFlight &) = delete;
  InFlight &operator=(const InFlight &) = delete;
  bool close() {
    open = false;
    const bool done = !cudaEventRecord(slot->done, s), used_a = note_use(s, a), used_b = note_use(s, b);
    return done && used_a && used_b;
  }
  ~InFlight() {
    if (open)
      close();
  }
};
} // namespace

void forget_call(Handle *h) {
  h->call = {};
  h->called = true;
  h->complex = false;
  h->last = nullptr;
}

int dgemm(Handle *h, cudaStream_t s, const Contract &c, char ta, char tb, int64_t m,
          int64_t n, int64_t k, double alpha, const double *A, int64_t lda,
          const double *B, int64_t ldb, double beta, double *C, int64_t ldc,
          const Options &opt) {
  int device = -1;
  if (h)
    forget_call(h);
  if (!h || cudaGetDevice(&device) || device != h->device)
    return status(M1Status::InvalidValue);
  const bool graph = capturing(s);
  // Events of ordinary calls cannot be mixed into a capture.
  if (graph && (!opt.fixed || opt.a || opt.b))
    return status(M1Status::NotSupported);
  Slot *slot = nullptr;
  if (graph) {
    size_t head = 0, body = 0;
    auto t = [](char x) { return int(x == 'T' || x == 't' || x == 'C' || x == 'c'); };
    if (opt.fixed->scheme == Scheme::ModularCRT &&
        !blas::fixed_workspace(*opt.fixed, {m, n, k, t(ta), t(tb)}, opt.allow_native,
                               &head, &body))
      return status(M1Status::PlanRejected);
    slot = h->acquire_reserved(head, body);
  } else {
    slot = h->acquire(s);
  }
  if (!slot)
    return status(M1Status::AllocFailed);
  if (!wait_ready(s, opt.a) || !wait_ready(s, opt.b) || !will_use(s, opt.a) || !will_use(s, opt.b))
    return status(M1Status::ExecutionFailed);
  DgemmPlan plan;
  plan.contract = &c;
  plan.cache = &h->cache;
  plan.native = opt.allow_native ? h->native : nullptr;
  plan.tuning = h->tuning.get();
  plan.fixed = opt.fixed;
  plan.fixed_status = opt.fixed ? slot->proved : nullptr;
  plan.prep_a = opt.a;
  plan.prep_b = opt.b;
  plan.bounds = &h->bounds;
  plan.panel_k = opt.panel_k;
  plan.scaled_k = opt.scaled_k;
  h->limit(&plan);
  plan.alpha_at = opt.alpha_at;
  plan.beta_at = opt.beta_at;
  plan.trace = graph ? nullptr : &slot->trace;
  std::optional<InFlight> busy;
  if (!graph)
    busy.emplace(slot, s, opt.a, opt.b);
  const int rc = blas::dgemm(s, plan, ta, tb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc,
                             &h->call, &slot->ws);
  h->last = slot;
  if (graph) {
    slot->captured = true;
    return rc;
  }
  // Also after a failure: part of the call may have been enqueued.
  return busy->close() ? rc : status(M1Status::ExecutionFailed);
}

int dgemm_batched(Handle *h, cudaStream_t s, const Contract &c, const blas::BatchedArgs &x,
                  bool allow_native) {
  int device = -1;
  if (h)
    forget_call(h);
  if (!h || cudaGetDevice(&device) || device != h->device)
    return status(M1Status::InvalidValue);
  if (capturing(s))
    return status(M1Status::NotSupported);
  Slot *slot = h->acquire(s);
  if (!slot)
    return status(M1Status::AllocFailed);
  InFlight busy(slot, s);
  const int rc = blas::dgemm_batched(s, c, allow_native ? h->native : nullptr, x, &h->call,
                                     &slot->ws, &slot->trace, h->tuning.get());
  h->last = slot;
  return busy.close() ? rc : status(M1Status::ExecutionFailed);
}

int zgemm(Handle *h, cudaStream_t s, const Contract &c, const ComplexArgs &x, bool allow_native) {
  int device = -1;
  if (h)
    forget_call(h);
  if (!h || cudaGetDevice(&device) || device != h->device)
    return status(M1Status::InvalidValue);
  if (capturing(s))
    return status(M1Status::NotSupported);
  Slot *slot = h->acquire(s);
  if (!slot)
    return status(M1Status::AllocFailed);
  InFlight busy(slot, s);
  slot->trace.reset(true);
  slot->outer.reset(true);
  h->last = slot;
  h->complex = true;
  DgemmDiag &d = h->call;
  const auto finish = [&](M1Status st) {
    return busy.close() ? status(st) : status(M1Status::ExecutionFailed);
  };
  const auto bad = [&](int arg) {
    d.bad_arg = arg;
    return finish(M1Status::InvalidValue);
  };
  const auto op = [](char t) { return t == 'n' ? 'N' : t == 't' ? 'T' : t == 'c' ? 'C' : t; };
  const char ta = op(x.transa), tb = op(x.transb);
  if (ta != 'N' && ta != 'T' && ta != 'C')
    return bad(1);
  if (tb != 'N' && tb != 'T' && tb != 'C')
    return bad(2);
  if (x.m < 0)
    return bad(3);
  if (x.n < 0)
    return bad(4);
  if (x.k < 0)
    return bad(5);
  const auto least = [](int64_t rows) { return rows > 1 ? rows : 1; };
  if (x.lda < least(ta == 'N' ? x.m : x.k))
    return bad(8);
  if (x.ldb < least(tb == 'N' ? x.k : x.n))
    return bad(10);
  if (x.ldc < least(x.m))
    return bad(13);
  const auto is = [](const double (&z)[2], double re) { return z[0] == re && z[1] == 0; };
  const bool nothing = is(x.alpha, 0) || !x.k;
  if (!x.m || !x.n || (nothing && is(x.beta, 1))) {
    d.path = DgemmPath::QuickReturn;
    return finish(M1Status::Ok);
  }
  if (!x.C)
    return bad(12);
  if (!nothing && !x.A)
    return bad(7);
  if (!nothing && !x.B)
    return bad(9);
  const int total = slot->outer.begin(s, Stage::Total);
  const auto done = [&](M1Status st) {
    if (st == M1Status::Ok)
      slot->outer.end(s, total);
    return finish(st);
  };
  // The whole call to native ZGEMM; C has not been touched yet.
  const auto native = [&](RejectReason why) {
    d.kernel_plan = {};
    d.kernel_plan.scheme = Scheme::Native;
    d.kernel_plan.fallback_reason = why;
    d.stages.workspace_bytes = 0;
    if (!allow_native) {
      d.path = DgemmPath::None;
      return done(why == RejectReason::NonFinite ? M1Status::NonFinite : M1Status::PlanRejected);
    }
    d.path = DgemmPath::Native;
    const int mark = slot->outer.begin(s, Stage::Native);
    if (native_zgemm(h->native, s, ta, tb, x.m, x.n, x.k, x.alpha, x.A, x.lda, x.B, x.ldb, x.beta,
                     x.C, x.ldc))
      return done(M1Status::ExecutionFailed);
    slot->outer.end(s, mark);
    return done(M1Status::Ok);
  };
  DeviceCaps caps;
  if (!current_caps(&caps))
    return done(M1Status::ExecutionFailed);
  if (!arch_supported(caps))
    return native(RejectReason::UnsupportedArch);
  if (nothing) {
    d.path = DgemmPath::BetaOnly;
    const bool real = x.beta[1] == 0;
    const int rc = real ? blas::scale_c(s, 2 * x.m, x.n, x.beta[0], x.C, 2 * x.ldc)
                        : blas::complex_scale(s, x.m, x.n, x.beta, x.C, x.ldc);
    return done(rc ? M1Status::ExecutionFailed : M1Status::Ok);
  }
  constexpr int64_t kMost = INT32_MAX / 2;
  if (x.m > kMost || x.k > kMost || x.n > INT32_MAX)
    return done(M1Status::NotSupported);
  // The real product takes as many multiply-adds as the native complex one.
  if (allow_native && h->tuning &&
      small_problem(*h->tuning, {2 * x.m, x.n, 2 * x.k, 0, 0}, c))
    return native(RejectReason::SmallProblem);
  // Real scalars act on the real and imaginary parts alone: the real epilogue does them.
  const bool real = x.alpha[1] == 0 && x.beta[1] == 0;
  const auto room = [](int64_t elements) { return (size_t(elements) * 8 + 255) & ~size_t(255); };
  const size_t a = room(blas::expanded_a_elements(x.m, x.k)),
               b = room(blas::expanded_b_elements(tb, x.n, x.k)),
               t = real ? 0 : room(2 * x.m * x.n), extra = a + b + t;
  // The planner sizes the real product and leaves room for its operands (a, b), even if the
  // call then does without them.
  Contract inner = c;
  if (c.workspace_limit) {
    if (extra >= c.workspace_limit)
      return native(RejectReason::Workspace);
    inner.workspace_limit -= extra;
  }
  if (t && slot->result.ensure(t))
    return native(RejectReason::Workspace);
  auto *T = static_cast<double *>(slot->result.ptr);
  DgemmPlan plan;
  plan.contract = &inner;
  plan.cache = &h->cache;
  plan.trace = &slot->trace;
  const blas::ComplexSource source{ta,    tb,    x.A,  x.lda, x.B,
                                   x.ldb, &slot->real_form, x.four_products};
  plan.complex = &source;
  h->limit(&plan);
  const auto rc = M1Status(blas::dgemm(s, plan, ta, tb, 2 * x.m, x.n, 2 * x.k, real ? x.alpha[0] : 1,
                                       x.A, 2 * x.lda, x.B, 2 * x.ldb, real ? x.beta[0] : 0,
                                       real ? x.C : T, real ? 2 * x.ldc : 2 * x.m, &d, &slot->ws));
  if (rc == M1Status::NonFinite || rc == M1Status::PlanRejected)
    return native(rc == M1Status::NonFinite ? RejectReason::NonFinite
                                            : d.kernel_plan.fallback_reason);
  if (rc != M1Status::Ok) {
    d.bad_arg = 0; // a position in another argument list
    return done(rc);
  }
  d.stages.workspace_bytes += t + d.real_form_bytes;
  d.kernel_plan.workspace_bytes += t + d.real_form_bytes;
  if (!real) {
    const int mark = slot->outer.begin(s, Stage::Crt);
    if (blas::complex_axpby(s, x.m, x.n, x.alpha, T, x.beta, x.C, x.ldc))
      return done(M1Status::ExecutionFailed);
    slot->outer.end(s, mark);
  }
  return done(M1Status::Ok);
}

int plan_info(const Handle *h, KernelPlan *out) {
  if (!h || !out || !h->called)
    return status(M1Status::InvalidValue);
  *out = h->call.kernel_plan;
  return 0;
}

const DgemmDiag &last_call(const Handle *h) { return h->call; }

int diagnostics(Handle *h, Diagnostics *out) {
  if (!h || !out || !h->called)
    return status(M1Status::InvalidValue);
  *out = {};
  if (!h->last) // it failed before anything was enqueued: no path, nothing proved, no times
    return 0;
  if (h->last->captured)
    return status(M1Status::NotSupported);
  if (cudaEventSynchronize(h->last->done) || !h->last->trace.resolve(out->ms))
    return status(M1Status::ExecutionFailed);
  if (h->complex) { // the stages of the real product and those around it
    float around[int(Stage::Count)];
    if (!h->last->outer.resolve(around))
      return status(M1Status::ExecutionFailed);
    for (int i = 0; i < int(Stage::Count); ++i)
      out->ms[i] = i == int(Stage::Total) ? around[i] : out->ms[i] + around[i];
  }
  out->path = h->call.path;
  out->plan = h->call.kernel_plan;
  out->workspace_bytes = h->call.stages.workspace_bytes;
  out->head_bytes = h->call.head_bytes;
  // The paths without a product (alpha == 0, K == 0) have nothing to prove.
  const int verdict = h->call.path == DgemmPath::Fixed ? *h->last->proved
                      : h->call.path == DgemmPath::Native || h->call.path == DgemmPath::None ? 0
                      : h->call.estimated ? 2 : 1;
  out->proved = verdict == 1;
  out->estimated = verdict == 2;
  return 0;
}

int reserve(Handle *h, const KernelPlan &p, const ProblemDesc &d, bool allow_native) {
  size_t head = 0, body = 0;
  if (!h || p.scheme != Scheme::ModularCRT || p.prepared ||
      !blas::fixed_workspace(p, d, allow_native, &head, &body))
    return status(M1Status::InvalidValue);
  Slot *slot = h->add();
  if (!slot)
    return status(M1Status::AllocFailed);
  if (slot->ws.ensure_head(head) || slot->ws.ensure(body)) {
    h->pool.pop_back();
    return status(M1Status::AllocFailed);
  }
  slot->reserved = true;
  return 0;
}

namespace {
// Scans the vectors of p into norms / side.
bool scan(cudaStream_t s, const Prepared &p, VecNorm *norms, SideStats *side,
          VecNorm *parts) {
  const int which = p.role == 0 ? p.trans : !p.trans;
  return !scan_side_stats(s, which, p.rows, p.cols, p.X, p.ld, norms, side, parts);
}
int64_t parts_of(const Prepared &p) {
  return (p.role == 0) == !p.trans ? row_parts(p.rows, p.cols) : 0;
}
size_t align(size_t x) { return (x + 255) & ~size_t(255); }
// Planes and bits this contract needs against an operand with the same
// statistics. For the default contract op(X) meets its own transpose, so that
// |A||B| has the right shape. 0 = nothing suitable.
M1Status budget(cudaStream_t s, const Contract &c, const Prepared &p, const VecNorm *norms,
                ProblemStats *d_stats, M1Workspace &ws, int *planes, int *bits) {
  ProblemStats st{p.host_side, p.host_side, {}, {}};
  // op(A) = op(X) and op(B) = op(X)^T, or the other way round: both are X.
  const int ta = p.role == 0 ? p.trans : !p.trans, tb = !ta;
  const ProblemDesc d{p.count, p.count, p.k, ta, tb};
  Contract want = proved(c);
  want.workspace_limit = 0;
  DeviceCaps caps;
  KernelPlan kp;
  if (!current_caps(&caps))
    return M1Status::ExecutionFailed;
  if (plan_select(d, want, st, caps, &kp))
    return M1Status::InvalidValue;
  const int64_t scratch =
      product_stats_useful(d, want, st, kp) ? product_scratch_bytes(p.count, p.count, p.k) : 0;
  if (scratch && !ws.ensure(size_t(scratch))) {
    uint32_t used = 0;
    const int first = first_window(st.a, st.b, p.k);
    for (int i = 0; i < kMaxWindows; ++i) {
      const int window = (first + i) % kMaxWindows;
      if (scan_product_stats(s, ta, tb, p.count, p.count, p.k, p.X, p.ld, p.X, p.ld, norms,
                             norms, window, used, ws.ptr, &d_stats->product) ||
          cudaMemcpyAsync(&st.product, &d_stats->product, sizeof(ProductStats),
                          cudaMemcpyDeviceToHost, s) ||
          cudaStreamSynchronize(s) || plan_select(d, want, st, caps, &kp))
        return M1Status::ExecutionFailed;
      if (kp.fallback_reason != RejectReason::PBasisExhausted)
        break;
      used |= 1u << window;
    }
  }
  if (kp.scheme != Scheme::ModularCRT)
    return M1Status::PlanRejected;
  *planes = kp.basis_s;
  *bits = p.role == 0 ? kp.qa : kp.qb;
  return M1Status::Ok;
}
} // namespace

int prepare(Handle *h, cudaStream_t s, const Contract &c, Role role, char trans,
            int64_t count, int64_t k, const double *X, int64_t ld, Prepared **out, int planes,
            int q) {
  const bool n = trans == 'N' || trans == 'n';
  const bool t = trans == 'T' || trans == 't' || trans == 'C' || trans == 'c';
  int device = -1;
  if (!h || !out || (!n && !t) || count < 1 || k < 1 || count > INT32_MAX ||
      k > INT32_MAX || !X || (planes != 0) != (q != 0) || planes < 0 ||
      (planes && !arith::find_basis(planes)) || q < 0 || q > 127 ||
      cudaGetDevice(&device) || device != h->device)
    return status(M1Status::InvalidValue);
  *out = nullptr;
  DeviceCaps caps;
  if (capturing(s) || !current_caps(&caps) || !arch_supported(caps))
    return status(M1Status::NotSupported);
  auto p = std::make_unique<Prepared>(); // zeros
  p->alive = std::make_shared<const int>(0);
  p->device = device;
  p->role = int(role);
  p->trans = t;
  p->count = count;
  p->k = k;
  p->X = X;
  p->ld = ld;
  const bool vectors_are_rows = (role == Role::A) == n; // of the stored matrix
  p->rows = vectors_are_rows ? count : k;
  p->cols = vectors_are_rows ? k : count;
  if (ld < p->rows)
    return status(M1Status::InvalidValue);
  Slot *slot = h->acquire(s);
  if (!slot)
    return status(M1Status::AllocFailed);
  slot->stream = s;
  slot->used = true;
  auto done = [&](M1Status st) {
    return cudaEventRecord(slot->done, s) ? status(M1Status::ExecutionFailed) : status(st);
  };
  const size_t norm_bytes = align(size_t(count) * sizeof(VecNorm));
  const size_t stat_bytes = align(sizeof(ProblemStats));
  if (slot->ws.ensure_head(stat_bytes + norm_bytes +
                           size_t(parts_of(*p)) * sizeof(VecNorm)))
    return done(M1Status::AllocFailed);
  auto *stats = static_cast<ProblemStats *>(slot->ws.head);
  auto *norms = reinterpret_cast<VecNorm *>(reinterpret_cast<uint8_t *>(stats) + stat_bytes);
  auto *parts = reinterpret_cast<VecNorm *>(reinterpret_cast<uint8_t *>(norms) + norm_bytes);
  if (cudaMemsetAsync(stats, 0, sizeof(ProblemStats), s) ||
      !scan(s, *p, norms, &stats->a, parts) ||
      cudaMemcpyAsync(&p->host_side, &stats->a, sizeof(SideStats), cudaMemcpyDeviceToHost,
                      s) ||
      cudaStreamSynchronize(s))
    return done(M1Status::ExecutionFailed);
  if (p->host_side.nonfinite)
    return done(M1Status::NonFinite);
  if (!planes)
    if (M1Status st = budget(s, c, *p, norms, stats, slot->ws, &planes, &q);
        st != M1Status::Ok)
      return done(st);
  p->s = planes;
  p->q = q;
  int64_t elems = 0, plane_bytes = 0;
  if (!blas::mul_nonneg(count, k, &elems) || !blas::mul_nonneg(elems, planes, &plane_bytes) ||
      plane_bytes > INT64_MAX / 2)
    return done(M1Status::InvalidValue);
  const size_t exp_bytes = align(size_t(count) * 4), side_bytes = align(sizeof(SideStats));
  p->bytes = align(size_t(plane_bytes)) + exp_bytes + norm_bytes + side_bytes;
  if (cudaMalloc(&p->memory, p->bytes))
    return done(M1Status::AllocFailed);
  auto *base = static_cast<uint8_t *>(p->memory);
  p->planes = reinterpret_cast<int8_t *>(base);
  base += align(size_t(plane_bytes));
  p->exp = reinterpret_cast<int32_t *>(base);
  base += exp_bytes;
  p->norms = reinterpret_cast<VecNorm *>(base);
  p->side = reinterpret_cast<SideStats *>(base + norm_bytes);
  const auto &table = *arith::find_basis(planes);
  const bool ok =
      !cudaEventCreateWithFlags(&p->ready, cudaEventDisableTiming) &&
      !cudaMemcpyAsync(p->norms, norms, size_t(count) * sizeof(VecNorm),
                       cudaMemcpyDeviceToDevice, s) &&
      !cudaMemcpyAsync(p->side, &stats->a, sizeof(SideStats), cudaMemcpyDeviceToDevice, s) &&
      !vector_exponents(s, count, p->norms, q, p->exp) &&
      !(vectors_are_rows
            ? sm120::encode_matrix_a_rowmajor(s, table, count, k, X, ld, p->exp, p->planes)
            : sm120::encode_matrix(s, 1, table, k, count, X, ld, p->exp, p->planes)) &&
      !cudaEventRecord(p->ready, s);
  static std::atomic<uint64_t> generation{0};
  p->generation = ++generation;
  if (!ok) {
    release(p.release());
    return done(M1Status::ExecutionFailed);
  }
  *out = p.release();
  return done(M1Status::Ok);
}

int prepared_validate(Handle *h, cudaStream_t s, const Prepared *p, bool *unchanged) {
  int device = -1;
  if (!h || !p || !unchanged || cudaGetDevice(&device) || device != h->device ||
      device != p->device)
    return status(M1Status::InvalidValue);
  if (capturing(s))
    return status(M1Status::NotSupported);
  Slot *slot = h->acquire(s);
  if (!slot)
    return status(M1Status::AllocFailed);
  if (!will_use(s, p))
    return status(M1Status::ExecutionFailed);
  slot->stream = s;
  slot->used = true;
  const size_t count = size_t(p->count), side = align(sizeof(SideStats)),
               norm = align(count * sizeof(VecNorm));
  std::vector<VecNorm> a(count), b(count);
  SideStats now;
  bool ok = !slot->ws.ensure_head(side + norm + size_t(parts_of(*p)) * sizeof(VecNorm));
  if (ok) {
    auto *base = static_cast<uint8_t *>(slot->ws.head);
    auto *norms = reinterpret_cast<VecNorm *>(base + side);
    ok = wait_ready(s, p) &&
         scan(s, *p, norms, reinterpret_cast<SideStats *>(base),
              reinterpret_cast<VecNorm *>(base + side + norm)) &&
         !cudaMemcpyAsync(&now, base, sizeof(now), cudaMemcpyDeviceToHost, s) &&
         !cudaMemcpyAsync(a.data(), norms, count * sizeof(VecNorm), cudaMemcpyDeviceToHost,
                          s) &&
         !cudaMemcpyAsync(b.data(), p->norms, count * sizeof(VecNorm),
                          cudaMemcpyDeviceToHost, s) &&
         !cudaStreamSynchronize(s);
  }
  if (cudaEventRecord(slot->done, s) || !note_use(s, p) || !ok)
    return status(M1Status::ExecutionFailed);
  *unchanged = now.nonfinite == p->host_side.nonfinite;
  for (size_t i = 0; i < count && *unchanged; ++i)
    *unchanged = a[i].emax == b[i].emax && a[i].lsb_min == b[i].lsb_min &&
                 a[i].l1 == b[i].l1 && a[i].inf == b[i].inf && a[i].nonzero == b[i].nonzero;
  return 0;
}

int release(Prepared *p) {
  if (!p)
    return 0;
  int rc = 0;
  for (auto &u : p->uses) {
    if (cudaEventSynchronize(u.second))
      rc = status(M1Status::ExecutionFailed);
    cudaEventDestroy(u.second);
  }
  if (p->ready) {
    if (cudaEventSynchronize(p->ready))
      rc = status(M1Status::ExecutionFailed);
    cudaEventDestroy(p->ready);
  }
  if (p->memory)
    cudaFree(p->memory);
  delete p;
  return rc;
}
} // namespace residuum::runtime
