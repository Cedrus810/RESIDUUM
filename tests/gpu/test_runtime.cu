// B-book Task 19: FixedPlan, workspace pool, PreparedMatrix, diagnostics, K
// panels, graph capture. References: the CPU gemm_ref with the plan's bits, or a
// direct native call.
#include "common/generators.h"
#include "dgemm_test_util.h"
#include "dispatcher/planner/planner.h"
#include "runtime/runtime.h"
#include <atomic>
#include <chrono>
#include <memory>
#include <new>
#include <thread>
// Host memory runs out on request, on this thread: the allocation number `fail_at` from now fails.
static thread_local long fail_at = -1;
#ifndef __CUDA_ARCH__ // nvcc takes these operators for device functions as well
void *operator new(size_t n) {
  if (fail_at >= 0 && fail_at-- == 0)
    throw std::bad_alloc();
  if (void *p = std::malloc(n ? n : 1))
    return p;
  throw std::bad_alloc();
}
void operator delete(void *p) noexcept { std::free(p); }
void operator delete(void *p, size_t) noexcept { std::free(p); }
#endif
using namespace residuum;
using namespace residuum::dispatch;
using namespace residuum::runtime;
using residuum::test::Family;
using residuum::test::generate;

struct Problem {
  int64_t m, n, k;
  char ta, tb;
  HostMat A, B, C;
};
static Problem make(Family f, double phi, int m, int n, int k, char ta, char tb, int seed) {
  auto p = generate(f, m, k, n, seed, phi);
  auto put = [](const std::vector<double> &x, int64_t r, int64_t c, bool t, int64_t extra) {
    HostMat h(t ? c : r, t ? r : c, (t ? c : r) + extra, kQnan);
    for (int64_t j = 0; j < c; ++j)
      for (int64_t i = 0; i < r; ++i)
        t ? h.set(j, i, x[size_t(i + j * r)]) : h.set(i, j, x[size_t(i + j * r)]);
    return h;
  };
  Problem q{m, n, k, ta, tb, put(p.a, m, k, op_is_t(ta), 1), put(p.b, k, n, op_is_t(tb), 2),
            HostMat(m, n, m + 3, kCanary)};
  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<double> u(-1, 1);
  for (int64_t j = 0; j < n; ++j)
    for (int64_t i = 0; i < m; ++i)
      q.C.set(i, j, u(rng));
  return q;
}
struct OnDevice {
  const Problem &p;
  DevBuf a, b, c;
  explicit OnDevice(const Problem &q) : p(q), a(q.A.bits, 1), b(q.B.bits, 1), c(q.C.bits, 1) {}
  int call(Handle *h, cudaStream_t s, const Contract &ct, double alpha, double beta,
           const Options &o = {}) const {
    return dgemm(h, s, ct, p.ta, p.tb, p.m, p.n, p.k, alpha, a.ptr, p.A.ld, b.ptr, p.B.ld,
                 beta, c.ptr, p.C.ld, o);
  }
  void reset() const {
    CUDA_OK(cudaMemcpy(c.ptr, p.C.bits.data(), p.C.bits.size() * 8, cudaMemcpyHostToDevice));
  }
};
static std::vector<uint64_t> reference(const Problem &p, const KernelPlan &kp, double alpha,
                                       double beta) {
  REQUIRE(!kp.outliers);
  return expected_c(DgemmPlan{M1Variant::V0, kp.basis_s, kp.qa, kp.qb}, p.ta, p.tb, p.m, p.n,
                    p.k, alpha, p.A, p.B, beta, p.C);
}
static std::vector<uint64_t> native(NativeBlas *h, const Problem &p, double alpha, double beta) {
  OnDevice d(p);
  REQUIRE(!native_dgemm(h, nullptr, op_is_t(p.ta), op_is_t(p.tb), p.m, p.n, p.k, alpha, d.a.ptr,
                        p.A.ld, d.b.ptr, p.B.ld, beta, d.c.ptr, p.C.ld));
  CUDA_OK(cudaDeviceSynchronize());
  return d.c.read();
}
static const char kOps[][2] = {{'N', 'N'}, {'T', 'N'}, {'N', 'T'}, {'T', 'T'}};
static const double kAb[][2] = {{1, 0}, {-2.5, 0}, {0.3, 0.5}};

// Same bits as SyncPlan if the data satisfy the plan; else native, or C untouched.
static void test_fixed(NativeBlas *ref) {
  Handle *h;
  REQUIRE(!create(&h));
  int good = 0, bad = 0, split = 0, window = 0, seed = 2000;
  const struct { Family f; double phi; } kinds[] = {
      {Family::Uniform, 1}, {Family::Normal, 1}, {Family::Phi, 2}, {Family::Phi, 4}};
  for (auto &kind : kinds)
    for (auto &op : kOps)
      for (auto &ab : kAb) {
        const Problem p = make(kind.f, kind.phi, 129, 97, 260, op[0], op[1], ++seed);
        OnDevice d(p);
        REQUIRE(!d.call(h, nullptr, {}, ab[0], ab[1]));
        KernelPlan kp;
        Diagnostics g;
        REQUIRE(!plan_info(h, &kp) && !diagnostics(h, &g));
        if (kp.scheme != Scheme::ModularCRT)
          continue;
        REQUIRE(g.path == DgemmPath::Emulated && g.proved);
        const auto want = d.c.read();
        split += kp.outliers != 0;
        window += kp.windows != 0;
        std::vector<KernelPlan> plans{kp};
        if (!kp.outliers) { // the other layouts
          kp.strassen = 1;
          REQUIRE(plan_blocks({p.m, p.n, p.k, op_is_t(p.ta), op_is_t(p.tb)}, 0, &kp));
          REQUIRE(kp.strassen);
          plans.push_back(kp);
        }
        REQUIRE(plan_blocks({p.m, p.n, p.k, op_is_t(p.ta), op_is_t(p.tb)}, 0, &kp, 128));
        plans.push_back(kp);
        for (const KernelPlan &q : plans)
          for (bool allow : {true, false}) {
            Options o;
            o.fixed = &q;
            o.allow_native = allow;
            d.reset();
            REQUIRE(!d.call(h, nullptr, {}, ab[0], ab[1], o));
            REQUIRE(!diagnostics(h, &g) && g.path == DgemmPath::Fixed && g.proved == 1);
            compare_c(d.c.read(), want, "fixed", p.m, p.n, p.k);
            ++good;
            // Other data under the same plan: too wide a range, or not finite.
            Problem wild = make(Family::Phi, 12, 129, 97, 260, op[0], op[1], ++seed);
            if (seed % 2) {
              wild = make(kind.f, kind.phi, 129, 97, 260, op[0], op[1], seed);
              wild.A.set(3, 5, seed % 4 == 1 ? NAN : INFINITY);
            }
            OnDevice w(wild);
            REQUIRE(!w.call(h, nullptr, {}, ab[0], ab[1], o));
            REQUIRE(!diagnostics(h, &g));
            if (g.proved)
              fprintf(stderr, "proved: seed=%d outliers=%d windows=%u strassen=%d block_k=%lld phi=%g\n",
                      seed, q.outliers, q.windows, q.strassen, (long long)q.block_k, kind.phi);
            REQUIRE(g.proved == 0);
            compare_c(w.c.read(), allow ? native(ref, wild, ab[0], ab[1]) : wild.C.bits,
                      allow ? "fixed, native" : "fixed, untouched", p.m, p.n, p.k);
            ++bad;
          }
      }
  REQUIRE(split && window);
  // A plan for another shape, and a limit the staging buffers exceed.
  const Problem p = make(Family::Uniform, 1, 64, 64, 64, 'N', 'N', 1);
  OnDevice d(p);
  REQUIRE(!d.call(h, nullptr, {}, 1, 0));
  KernelPlan kp;
  REQUIRE(!plan_info(h, &kp));
  Options o;
  o.fixed = &kp;
  Contract limit;
  limit.workspace_limit = kp.workspace_bytes;
  d.reset();
  REQUIRE(d.call(h, nullptr, limit, 1, 0, o) == int(M1Status::PlanRejected));
  kp.block_m = 32;
  kp.workspace_bytes = 1;
  REQUIRE(d.call(h, nullptr, {}, 1, 0, o) == int(M1Status::PlanRejected));
  CUDA_OK(cudaDeviceSynchronize());
  compare_c(d.c.read(), p.C.bits, "bad plan", 64, 64, 64);
  REQUIRE(!destroy(h));
  printf("PASS FixedPlan: %d proved calls == SyncPlan, %d unproved == native or C untouched "
         "(%d plans with outlier split, %d with |A||B| windows)\n",
         good, bad, split, window);
}

// The host never waits in a FixedPlan call; plan_info is ready at once.
static void test_no_wait() {
  Handle *h;
  REQUIRE(!create(&h));
  cudaStream_t s;
  CUDA_OK(cudaStreamCreate(&s));
  const Problem p = make(Family::Uniform, 1, 200, 150, 170, 'N', 'T', 5);
  OnDevice d(p);
  REQUIRE(!d.call(h, s, {}, 1, 0));
  KernelPlan kp, again;
  REQUIRE(!plan_info(h, &kp));
  Options o;
  o.fixed = &kp;
  REQUIRE(!d.call(h, s, {}, 1, 0, o)); // allocates
  CUDA_OK(cudaStreamSynchronize(s));
  d.reset();
  CUDA_OK(cudaLaunchHostFunc(
      s, [](void *) { std::this_thread::sleep_for(std::chrono::milliseconds(500)); }, nullptr));
  const auto t0 = std::chrono::steady_clock::now();
  REQUIRE(!d.call(h, s, {}, 1, 0, o));
  REQUIRE(!plan_info(h, &again) && again.basis_s == kp.basis_s);
  const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  REQUIRE(cudaStreamQuery(s) == cudaErrorNotReady && ms < 400);
  Diagnostics g;
  REQUIRE(!diagnostics(h, &g) && g.proved == 1 && g.ms[int(Stage::Total)] > 0 &&
          g.ms[int(Stage::Native)] > 0 && g.ms[int(Stage::Sync)] == 0);
  compare_c(d.c.read(), reference(p, kp, 1, 0), "no wait", p.m, p.n, p.k);
  // Destroying the handle waits for calls in flight.
  d.reset();
  CUDA_OK(cudaLaunchHostFunc(
      s, [](void *) { std::this_thread::sleep_for(std::chrono::milliseconds(200)); }, nullptr));
  REQUIRE(!d.call(h, s, {}, 1, 0, o));
  REQUIRE(!destroy(h));
  REQUIRE(cudaStreamQuery(s) == cudaSuccess);
  compare_c(d.c.read(), reference(p, kp, 1, 0), "destroy", p.m, p.n, p.k);
  CUDA_OK(cudaStreamDestroy(s));
  printf("PASS FixedPlan returns behind a blocked stream in %.2f ms; destroy waits\n", ms);
}

// One handle, two streams, no waiting in between.
static void test_streams() {
  Handle *h;
  REQUIRE(!create(&h));
  cudaStream_t s[2];
  for (auto &x : s)
    CUDA_OK(cudaStreamCreate(&x));
  std::vector<Problem> ps;
  for (int i = 0; i < 6; ++i)
    ps.push_back(make(i % 2 ? Family::Normal : Family::Uniform, 1, 65 + 50 * i, 210 - 30 * i,
                      100 + 77 * i, kOps[i % 4][0], kOps[i % 4][1], 2300 + i));
  std::vector<std::unique_ptr<OnDevice>> d;
  std::vector<KernelPlan> plans(50);
  for (int i = 0; i < 50; ++i) {
    d.push_back(std::make_unique<OnDevice>(ps[size_t(i % 6)]));
    REQUIRE(!d.back()->call(h, s[i % 2], {}, 1, 0));
    REQUIRE(!plan_info(h, &plans[size_t(i)]));
  }
  for (auto x : s)
    CUDA_OK(cudaStreamSynchronize(x));
  for (int i = 0; i < 50; ++i) {
    const Problem &p = ps[size_t(i % 6)];
    compare_c(d[size_t(i)]->c.read(), reference(p, plans[size_t(i)], 1, 0), "streams", p.m,
              p.n, p.k);
  }
  REQUIRE(!destroy(h));
  for (auto x : s)
    CUDA_OK(cudaStreamDestroy(x));
  printf("PASS one handle, 50 calls alternating between two streams\n");
}

static void test_threads(int calls) {
  auto work = [&](int id) {
    Handle *h;
    REQUIRE(!create(&h));
    cudaStream_t s;
    CUDA_OK(cudaStreamCreate(&s));
    std::mt19937 rng(unsigned(77 + id));
    for (int i = 0; i < calls; ++i) {
      auto &op = kOps[rng() % 4];
      auto &ab = kAb[rng() % 3];
      const Problem p = make(rng() % 2 ? Family::Normal : Family::Uniform, 1,
                             int(1 + rng() % 150), int(1 + rng() % 150), int(2 + rng() % 200),
                             op[0], op[1], int(rng() % 100000));
      OnDevice d(p);
      REQUIRE(!d.call(h, s, {}, ab[0], ab[1]));
      CUDA_OK(cudaStreamSynchronize(s));
      KernelPlan kp;
      REQUIRE(!plan_info(h, &kp));
      if (kp.scheme == Scheme::ModularCRT && !kp.outliers)
        compare_c(d.c.read(), reference(p, kp, ab[0], ab[1]), "threads", p.m, p.n, p.k);
    }
    REQUIRE(!destroy(h));
    CUDA_OK(cudaStreamDestroy(s));
  };
  std::thread a(work, 0), b(work, 1);
  a.join();
  b.join();
  printf("PASS two threads, two handles, two streams, %d calls each\n", calls);
}

static void test_prepared() {
  Handle *h;
  REQUIRE(!create(&h));
  int count = 0, rejected = 0, bounds = 0;
  for (Accuracy acc : {Accuracy::NativeCompat, Accuracy::FastFp64})
    for (Family f : {Family::Uniform, Family::Normal})
      for (auto &op : kOps) {
        const Contract c{acc};
        const Problem first = make(f, 1, 140, 130, 210, op[0], op[1], 2500 + count);
        OnDevice d0(first);
        Prepared *a = nullptr, *b = nullptr;
        REQUIRE(!prepare(h, nullptr, c, Role::A, op[0], 140, 210, d0.a.ptr, first.A.ld, &a));
        REQUIRE(!prepare(h, nullptr, c, Role::B, op[1], 130, 210, d0.b.ptr, first.B.ld, &b));
        for (int i = 0; i < 3; ++i) {
          Problem p = first;
          if (i) { // another B for the same A
            p.B = make(f, 1, 140, 130, 210, op[0], op[1], 2600 + count).B;
          }
          OnDevice d(p);
          for (int mask : {1, 2, 3}) {
            if (i && mask != 1)
              continue;
            Options o;
            o.a = mask & 1 ? a : nullptr;
            o.b = mask & 2 ? b : nullptr;
            d.reset();
            auto &ab = kAb[count % 3];
            // The arguments a prepared operand replaces are ignored.
            REQUIRE(!dgemm(h, nullptr, c, p.ta, p.tb, p.m, p.n, p.k, ab[0],
                           o.a ? nullptr : d.a.ptr, o.a ? 0 : p.A.ld,
                           o.b ? nullptr : d.b.ptr, o.b ? 0 : p.B.ld, ab[1], d.c.ptr, p.C.ld,
                           o));
            CUDA_OK(cudaDeviceSynchronize());
            KernelPlan kp;
            REQUIRE(!plan_info(h, &kp) && kp.scheme == Scheme::ModularCRT &&
                    kp.prepared == mask && (!o.a || kp.qa == a->q) && (!o.b || kp.qb == b->q));
            compare_c(d.c.read(), reference(p, kp, ab[0], ab[1]), "prepared", p.m, p.n, p.k);
            if (mask == 3) { // the same pair again: its |A||B| bound is known
              Diagnostics once, again;
              REQUIRE(!diagnostics(h, &once));
              d.reset();
              REQUIRE(!d.call(h, nullptr, c, ab[0], ab[1], o));
              REQUIRE(!diagnostics(h, &again) && again.ms[int(Stage::Product)] == 0);
              KernelPlan same;
              REQUIRE(!plan_info(h, &same) && same.basis_s == kp.basis_s && same.windows == kp.windows);
              compare_c(d.c.read(), reference(p, kp, ab[0], ab[1]), "prepared, again", p.m, p.n, p.k);
              bounds += once.ms[int(Stage::Product)] > 0;
            }
            // The same through a FixedPlan.
            o.fixed = &kp;
            d.reset();
            REQUIRE(!d.call(h, nullptr, c, ab[0], ab[1], o));
            Diagnostics g;
            REQUIRE(!diagnostics(h, &g) && g.proved == 1);
            compare_c(d.c.read(), reference(p, kp, ab[0], ab[1]), "prepared, fixed", p.m, p.n,
                      p.k);
            ++count;
          }
        }
        // Wrong role, transpose, length.
        Options o;
        o.a = b;
        REQUIRE(d0.call(h, nullptr, c, 1, 0, o) == int(M1Status::InvalidValue));
        o.a = a;
        REQUIRE(dgemm(h, nullptr, c, op_is_t(op[0]) ? 'N' : 'T', op[1], 140, 130, 210, 1,
                      nullptr, 0, d0.b.ptr, first.B.ld, 0, d0.c.ptr, first.C.ld,
                      o) == int(M1Status::InvalidValue));
        REQUIRE(dgemm(h, nullptr, c, op[0], op[1], 139, 130, 210, 1, nullptr, 0, d0.b.ptr,
                      first.B.ld, 0, d0.c.ptr, first.C.ld, o) == int(M1Status::InvalidValue));
        rejected += 3;
        bool same = false;
        REQUIRE(!prepared_validate(h, nullptr, a, &same) && same);
        const double big = 1e3;
        CUDA_OK(cudaMemcpy(d0.a.ptr, &big, 8, cudaMemcpyHostToDevice));
        REQUIRE(!prepared_validate(h, nullptr, a, &same) && !same);
        REQUIRE(!release(a) && !release(b));
      }
  REQUIRE(bounds > 0);
  // Too few bits for the contract: the call goes back to the source matrix.
  const Problem p = make(Family::Uniform, 1, 90, 80, 100, 'N', 'N', 3);
  OnDevice d(p);
  Prepared *a = nullptr;
  REQUIRE(!prepare(h, nullptr, {}, Role::A, 'N', 90, 100, d.a.ptr, p.A.ld, &a, 8, 20));
  Options o;
  o.a = a;
  REQUIRE(!d.call(h, nullptr, {}, 1, 0, o));
  CUDA_OK(cudaDeviceSynchronize());
  KernelPlan kp;
  REQUIRE(!plan_info(h, &kp) && kp.scheme == Scheme::ModularCRT && !kp.prepared);
  compare_c(d.c.read(), reference(p, kp, 1, 0), "prepared, too few bits", 90, 80, 100);
  REQUIRE(!release(a));
  Problem nan = p;
  nan.A.set(1, 1, NAN);
  OnDevice dn(nan);
  REQUIRE(prepare(h, nullptr, {}, Role::A, 'N', 90, 100, dn.a.ptr, p.A.ld, &a) ==
              int(M1Status::NonFinite) && !a);
  REQUIRE(!destroy(h));
  printf("PASS PreparedMatrix: %d products (A, B, both; also FixedPlan) == reference, %d "
         "misuses refused, validate, too few bits, NaN\n",
         count, rejected);
}

// Prepared bits that are too few: the call starts over from the source matrices and must keep the
// accuracy of prepared calls. Row 128 is the only one the sample of NativeLevel does not see.
static void test_prepared_retry() {
  Handle *h;
  REQUIRE(!create(&h));
  Problem p{129, 1, 2, 'N', 'N', HostMat(129, 2, 129, 0), HostMat(2, 1, 2, 0), HostMat(129, 1, 129, kCanary)};
  for (int i = 0; i < 129; ++i)
    p.A.set(i, 0, 1), p.A.set(i, 1, i < 128 ? 1 : 0x1p-70);
  p.B.set(0, 0, 0), p.B.set(1, 0, 1);
  OnDevice d(p);
  const Contract level{Accuracy::NativeLevel};
  KernelPlan kp;
  Diagnostics g;
  // The plain call: an estimate, and reported as one, also through a FixedPlan.
  REQUIRE(!d.call(h, nullptr, level, 1, 0) && !plan_info(h, &kp) && !diagnostics(h, &g));
  REQUIRE(g.path == DgemmPath::Emulated && !g.proved && g.estimated && g.head_bytes > 0);
  Options o;
  o.fixed = &kp;
  o.allow_native = false;
  REQUIRE(!d.call(h, nullptr, level, 1, 0, o) && !diagnostics(h, &g));
  REQUIRE(g.path == DgemmPath::Fixed && !g.proved && g.estimated);
  Prepared *b = nullptr;
  REQUIRE(!prepare(h, nullptr, level, Role::B, 'N', 1, 2, d.b.ptr, p.B.ld, &b));
  o = {};
  o.b = b;
  d.reset();
  REQUIRE(!d.call(h, nullptr, level, 1, 0, o) && !plan_info(h, &kp) && !diagnostics(h, &g));
  REQUIRE(kp.scheme == Scheme::ModularCRT && !kp.prepared); // it did start over
  REQUIRE(g.proved && !g.estimated);
  const auto c = d.c.read();
  for (int i = 0; i < 129; ++i)
    REQUIRE(std::bit_cast<double>(c[size_t(i)]) == (i < 128 ? 1 : 0x1p-70));
  REQUIRE(!release(b));
  // Exact operands are proved, whatever let them through.
  const Problem q = make(Family::Uniform, 1, 40, 30, 20, 'N', 'N', 7);
  Problem ints = q;
  for (HostMat *x : {&ints.A, &ints.B})
    for (int64_t j = 0; j < x->cols; ++j)
      for (int64_t i = 0; i < x->rows; ++i)
        x->set(i, j, double((i * 7 + j * 3) % 11) - 5);
  OnDevice e(ints);
  REQUIRE(!e.call(h, nullptr, level, 1, 0) && !diagnostics(h, &g) && g.proved && !g.estimated);
  REQUIRE(!destroy(h));
  printf("PASS prepared operands with too few bits keep NativeCompat; estimates are not called proofs\n");
}

// Two threads with a handle and a stream each use the same prepared operands.
static void test_prepared_shared(int calls) {
  const Problem p = make(Family::Uniform, 1, 140, 130, 210, 'N', 'T', 2700);
  OnDevice d(p);
  Handle *h;
  Prepared *a = nullptr, *b = nullptr;
  REQUIRE(!create(&h));
  REQUIRE(!prepare(h, nullptr, {}, Role::A, 'N', 140, 210, d.a.ptr, p.A.ld, &a));
  REQUIRE(!prepare(h, nullptr, {}, Role::B, 'T', 130, 210, d.b.ptr, p.B.ld, &b));
  std::atomic<int> ready{0};
  auto work = [&] {
    Handle *mine;
    REQUIRE(!create(&mine));
    std::vector<cudaStream_t> s(8); // each adds an entry to the list of uses
    for (auto &x : s)
      CUDA_OK(cudaStreamCreate(&x));
    OnDevice out(p);
    Options o;
    o.a = a, o.b = b;
    ++ready;
    while (ready < 2) {
    }
    for (int i = 0; i < calls; ++i) {
      out.reset();
      const cudaStream_t on = s[size_t(i % 8)];
      REQUIRE(!out.call(mine, on, {}, 1, 0, o));
      CUDA_OK(cudaStreamSynchronize(on));
      KernelPlan kp;
      REQUIRE(!plan_info(mine, &kp) && kp.prepared == 3);
      if (i % 8 == 0)
        compare_c(out.c.read(), reference(p, kp, 1, 0), "shared prepared", p.m, p.n, p.k);
    }
    REQUIRE(!destroy(mine));
    for (auto x : s)
      CUDA_OK(cudaStreamDestroy(x));
  };
  std::thread one(work), two(work);
  one.join(), two.join();
  REQUIRE(!release(a) && !release(b) && !destroy(h));
  printf("PASS two handles on two threads share prepared operands, %d calls each\n", calls);
}

// Every host allocation of a call fails in turn. Either C is untouched, or the call succeeds.
static void test_no_host_memory() {
  int thrown = 0, survived = 0;
  for (bool prepared : {false, true}) {
    const Problem p = make(prepared ? Family::Uniform : Family::Phi, prepared ? 1 : 4, 300, 280, 150, 'N', 'N', 2800);
    OnDevice d(p);
    Handle *h;
    REQUIRE(!create(&h));
    Prepared *a = nullptr;
    Options o;
    if (prepared) {
      REQUIRE(!prepare(h, nullptr, {}, Role::A, 'N', 300, 150, d.a.ptr, p.A.ld, &a));
      o.a = a;
    }
    REQUIRE(!d.call(h, nullptr, {}, .3, .5, o)); // kernels are loaded, cuBLAS is set up
    CUDA_OK(cudaDeviceSynchronize());
    const auto want = d.c.read();
    for (long at = 0;; ++at) {
      cudaStream_t s; // new to the object and to the handle: every list grows
      CUDA_OK(cudaStreamCreate(&s));
      Handle *fresh;
      REQUIRE(!create(&fresh));
      d.reset();
      int rc = 0;
      bool threw = false;
      fail_at = at;
      try {
        rc = d.call(fresh, s, {}, .3, .5, o);
      } catch (const std::bad_alloc &) {
        threw = true;
      }
      const bool reached = fail_at < 0;
      fail_at = -1;
      REQUIRE(threw || !rc);
      CUDA_OK(cudaStreamSynchronize(s));
      compare_c(d.c.read(), threw ? p.C.bits : want, threw ? "no memory, untouched" : "no memory, done", p.m, p.n, p.k);
      threw ? ++thrown : survived += reached;
      d.reset(); // the handle still works
      REQUIRE(!d.call(fresh, s, {}, .3, .5, o));
      CUDA_OK(cudaStreamSynchronize(s));
      compare_c(d.c.read(), want, "after no memory", p.m, p.n, p.k);
      REQUIRE(!destroy(fresh));
      CUDA_OK(cudaStreamDestroy(s));
      if (!reached)
        break;
    }
    REQUIRE(!a || !release(a));
    REQUIRE(!destroy(h));
  }
  REQUIRE(thrown && survived); // both kinds of allocation were met
  printf("PASS host allocation failures: %d calls left C alone, %d went on without the times\n", thrown, survived);
}

static std::vector<uint64_t> device_c(Handle *h, const double *A, const double *B, double *C,
                                      int64_t m, int64_t n, int64_t k, const Contract &c,
                                      const Options &o, KernelPlan *kp) {
  CUDA_OK(cudaMemset(C, 0xff, size_t(m * n) * 8));
  REQUIRE(!dgemm(h, nullptr, c, 'N', 'N', m, n, k, 1, A, m, B, k, 0, C, m, o));
  REQUIRE(!plan_info(h, kp));
  std::vector<uint64_t> out(size_t(m * n));
  CUDA_OK(cudaMemcpy(out.data(), C, out.size() * 8, cudaMemcpyDeviceToHost));
  return out;
}
// Both streaming modes on the shapes of the plan, and a K that needs panels.
static void test_streaming() {
  size_t free0 = 0, free1 = 0, total = 0;
  CUDA_OK(cudaMemGetInfo(&free0, &total));
  const int64_t shapes[][3] = {{1024, 1024, 4096}, {4096, 4096, 1024}, {128, 128, 1 << 19}};
  for (auto &sh : shapes) {
    const int64_t m = sh[0], n = sh[1], k = sh[2];
    Handle *h;
    REQUIRE(!create(&h));
    std::vector<double> a(size_t(m * k)), b(size_t(k * n));
    std::mt19937_64 rng(9);
    std::uniform_real_distribution<double> u(-1, 1);
    for (auto &x : a)
      x = u(rng);
    for (auto &x : b)
      x = u(rng);
    double *A, *B, *C;
    CUDA_OK(cudaMalloc(&A, a.size() * 8));
    CUDA_OK(cudaMalloc(&B, b.size() * 8));
    CUDA_OK(cudaMalloc(&C, size_t(m * n) * 8));
    CUDA_OK(cudaMemcpy(A, a.data(), a.size() * 8, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(B, b.data(), b.size() * 8, cudaMemcpyHostToDevice));
    KernelPlan whole, part;
    const auto want = device_c(h, A, B, C, m, n, k, {}, {}, &whole);
    REQUIRE(whole.block_m == m && whole.block_n == n && whole.block_k == k);
    Options o;
    o.panel_k = 256;
    REQUIRE(device_c(h, A, B, C, m, n, k, {}, o, &part) == want);
    REQUIRE(part.block_k == 256);
    // Panels need a second set of residues: they only save memory for a long K.
    REQUIRE((part.workspace_bytes < whole.workspace_bytes) == (k > m));
    Contract limit;
    limit.workspace_limit = whole.workspace_bytes / 3;
    REQUIRE(device_c(h, A, B, C, m, n, k, limit, {}, &part) == want &&
            part.workspace_bytes <= limit.workspace_limit);
    // One 128 x 128 tile cannot shrink along M/N: the planner turns to K panels.
    REQUIRE(m == 128 ? part.block_k < k : part.block_k == k && (part.block_m < m || part.block_n < n));
    CUDA_OK(cudaFree(A));
    CUDA_OK(cudaFree(B));
    CUDA_OK(cudaFree(C));
    REQUIRE(!destroy(h));
  }
  CUDA_OK(cudaMemGetInfo(&free1, &total));
  if (free1 != free0) // other processes on the GPU change it as well
    printf("  free device memory changed by %lld bytes\n", (long long)free1 - (long long)free0);
  printf("PASS streaming: K panels and M/N blocks bit-identical to one block (3 shapes)\n");
}

static void test_graph() {
  Handle *h;
  REQUIRE(!create(&h));
  cudaStream_t s;
  CUDA_OK(cudaStreamCreate(&s));
  const int m = 130, n = 70, k = 200;
  Problem p = make(Family::Uniform, 1, m, n, k, 'N', 'T', 40);
  OnDevice d(p);
  REQUIRE(!d.call(h, s, {}, 1, 0));
  CUDA_OK(cudaStreamSynchronize(s));
  KernelPlan kp;
  REQUIRE(!plan_info(h, &kp) && !reserve(h, kp, {m, n, k, 0, 1}, true));
  Options o;
  o.fixed = &kp;
  cudaGraph_t graph;
  cudaGraphExec_t exec;
  CUDA_OK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
  REQUIRE(d.call(h, s, {}, 1, 0) == int(M1Status::NotSupported)); // SyncPlan
  REQUIRE(!d.call(h, s, {}, 1, 0, o));
  REQUIRE(d.call(h, s, {}, 1, 0, o) == int(M1Status::AllocFailed)); // one reserve, one call
  CUDA_OK(cudaStreamEndCapture(s, &graph));
  CUDA_OK(cudaGraphInstantiate(&exec, graph, 0));
  for (int i = 0; i < 10; ++i) {
    p = make(Family::Uniform, 1, m, n, k, 'N', 'T', 50 + i);
    CUDA_OK(cudaMemcpy(d.a.ptr, p.A.bits.data(), p.A.bits.size() * 8, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d.b.ptr, p.B.bits.data(), p.B.bits.size() * 8, cudaMemcpyHostToDevice));
    d.reset();
    CUDA_OK(cudaGraphLaunch(exec, s));
    // Ordinary calls in between must not touch the memory of the graph.
    OnDevice other(p);
    REQUIRE(!other.call(h, s, {}, 1, 0));
    CUDA_OK(cudaStreamSynchronize(s));
    compare_c(d.c.read(), reference(p, kp, 1, 0), "graph", m, n, k);
  }
  CUDA_OK(cudaGraphExecDestroy(exec));
  CUDA_OK(cudaGraphDestroy(graph));
  REQUIRE(!destroy(h));
  CUDA_OK(cudaStreamDestroy(s));
  printf("PASS graph capture of a FixedPlan, 10 replays with new data; SyncPlan refused\n");
}

// Three budgets, the same bits (B-book Task 25): one scale, Strassen, repaired elements, panels
// with scales of their own, more terms than one kernel takes, and a complex product.
static void test_budgets(bool small) {
  struct Case {
    Family f;
    double phi;
    int m, n, k;
    double alpha, beta;
  };
  std::vector<Case> cases{{Family::Phi, 4, 4300, 4200, 300, 1, 0},      {Family::Rare, 70, 4300, 4200, 200, .3, -1.7},
                          {Family::Blocks, 60, 4300, 4200, 512, 1, 0},  {Family::Uniform, 1, 130, 4200, 16900, 1, 0}};
  if (!small)
    cases.push_back({Family::Uniform, 1, 8200, 8200, 8200, 1, 0});
  Handle *h;
  REQUIRE(!create(&h) && set_budget(h, Budget(3)) && set_budget(h, Budget(-1)));
  bool repaired = false, scaled = false, strassen = false, terms = false;
  for (const Case &c : cases) {
    const auto p = generate(c.f, c.m, c.k, c.n, 25, c.phi);
    const size_t elements = size_t(c.m) * size_t(c.n);
    std::vector<uint64_t> old(elements), want(elements), got(elements);
    std::mt19937_64 rng(25);
    for (auto &x : old)
      x = std::bit_cast<uint64_t>(double(int64_t(rng())) * 0x1p-63);
    double *A, *B, *C;
    CUDA_OK(cudaMalloc(&A, p.a.size() * 8));
    CUDA_OK(cudaMalloc(&B, p.b.size() * 8));
    CUDA_OK(cudaMalloc(&C, elements * 8));
    CUDA_OK(cudaMemcpy(A, p.a.data(), p.a.size() * 8, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(B, p.b.data(), p.b.size() * 8, cudaMemcpyHostToDevice));
    uint64_t bytes = 0;
    for (Budget b : {Budget::Performance, Budget::Balanced, Budget::Background}) {
      CUDA_OK(cudaMemcpy(C, old.data(), elements * 8, cudaMemcpyHostToDevice));
      REQUIRE(!set_budget(h, b));
      REQUIRE(!dgemm(h, nullptr, {}, 'N', 'N', c.m, c.n, c.k, c.alpha, A, c.m, B, c.k, c.beta, C, c.m));
      auto &out = b == Budget::Performance ? want : got;
      CUDA_OK(cudaMemcpy(out.data(), C, elements * 8, cudaMemcpyDeviceToHost));
      KernelPlan kp;
      REQUIRE(!plan_info(h, &kp) && kp.scheme == Scheme::ModularCRT);
      if (b == Budget::Performance) {
        repaired |= kp.repaired > 0, scaled |= kp.scaled_k > 0, strassen |= kp.strassen != 0;
        bytes = kp.workspace_bytes;
        continue;
      }
      const int64_t most = b == Budget::Balanced ? 8192 : 4096;
      REQUIRE(kp.block_m <= most && kp.block_n <= most && !kp.strassen);
      REQUIRE(b == Budget::Balanced || kp.block_k <= 16384);
      terms |= kp.block_k < c.k && !kp.scaled_k;
      REQUIRE(kp.workspace_bytes <= bytes || kp.block_k < c.k);
      REQUIRE(!std::memcmp(want.data(), got.data(), elements * 8));
    }
    for (double *x : {A, B, C})
      cudaFree(x);
  }
  REQUIRE(repaired && scaled && terms && (small || kStrassenMin > 8200 || strassen));
  { // complex, 4M
    const int m = 2100, n = 4200, k = 64;
    const auto p = generate(Family::Normal, 2 * m, k, 2 * n, 26);
    std::vector<uint64_t> bits(p.a.size());
    std::memcpy(bits.data(), p.a.data(), bits.size() * 8);
    const DevBuf A(bits, 0);
    bits.resize(p.b.size());
    std::memcpy(bits.data(), p.b.data(), bits.size() * 8);
    const DevBuf B(bits, 0);
    std::vector<uint64_t> want;
    for (Budget b : {Budget::Performance, Budget::Background}) {
      const DevBuf C(std::vector<uint64_t>(size_t(2 * m) * size_t(n), kCanary), 0);
      REQUIRE(!set_budget(h, b));
      REQUIRE(!zgemm(h, nullptr, {}, {'N', 'N', m, n, k, {1, 0}, A.ptr, m, B.ptr, k, {0, 0}, C.ptr, m, true}));
      CUDA_OK(cudaDeviceSynchronize());
      KernelPlan kp;
      REQUIRE(!plan_info(h, &kp) && (b == Budget::Performance) == (kp.block_n == n && kp.block_m == 2 * m));
      if (want.empty())
        want = C.read();
      else
        REQUIRE(want == C.read());
    }
  }
  REQUIRE(!destroy(h));
  printf("PASS three budgets, bit-identical (%zu problems, 1 complex)\n", cases.size());
}

int main(int argc, char **argv) {
  const bool mem = argc > 1 && !std::strcmp(argv[1], "--memcheck");
  NativeBlas *ref;
  REQUIRE(!native_create(&ref, 0));
  test_no_wait();
  test_budgets(argc > 1 && !std::strcmp(argv[1], "--memcheck"));
  test_prepared();
  test_prepared_retry();
  test_prepared_shared(mem ? 16 : 400);
  if (!mem)
    test_no_host_memory();
  test_streams();
  test_threads(mem ? 10 : 200);
  test_graph();
  test_fixed(ref); // lets Inf and NaN through every kernel
  if (!mem)
    test_streaming();
  REQUIRE(!native_destroy(ref));
  printf("ALL TASK 19 RUNTIME TESTS PASSED\n");
}
