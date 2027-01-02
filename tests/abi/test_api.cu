// Behaviour of the C ABI (B-book Task 21). Links libresiduum.so; the CPU reference is
// linked separately and never sees the library.
#include "gpu/dgemm_test_util.h"
#include <residuum/blas.h>
#define OK(x) REQUIRE((x) == RESIDUUM_STATUS_SUCCESS)
static int last_param(residuum_handle h) {
  int p = -1;
  const char *msg = nullptr;
  OK(residuum_get_last_error(h, &p, &msg));
  REQUIRE(msg && *msg);
  return p;
}
static residuum_plan_info info_of(residuum_handle h) {
  residuum_plan_info i;
  i.struct_size = sizeof i;
  OK(residuum_get_plan_info(h, &i));
  return i;
}
static residuum_diagnostics diag_of(residuum_handle h) {
  residuum_diagnostics d;
  d.struct_size = sizeof d;
  OK(residuum_get_diagnostics(h, &d));
  return d;
}
struct Problem {
  int m, n, k;
  HostMat A, B, C; // op(A) = A, op(B) = B^T
  Problem(int m, int n, int k, int seed, Dist d = Dist::Uniform)
      : m(m), n(n), k(k), A(m, k, m + 1, kQnan), B(n, k, n + 2, kQnan), C(m, n, m + 3, kCanary) {
    std::mt19937_64 rng(uint64_t(seed) + 1);
    fill(A, d, rng);
    fill(B, d, rng);
    HostMat c(m, n, m, 0);
    fill(c, Dist::Uniform, rng);
    for (int j = 0; j < n; ++j)
      for (int i = 0; i < m; ++i)
        C.set(i, j, c.get(i, j));
  }
  std::vector<uint64_t> want(residuum_handle h, double alpha, double beta) const {
    return want(info_of(h), alpha, beta);
  }
  std::vector<uint64_t> want(const residuum_plan_info &i, double alpha, double beta) const {
    REQUIRE(i.moduli >= 2);
    return expected_c(DgemmPlan{M1Variant::V0, i.moduli, i.bits_a, i.bits_b}, 'N', 'T', m, n, k,
                      alpha, A, B, beta, C);
  }
};
struct Device {
  const Problem &p;
  DevBuf a, b, c;
  double *scalars;
  explicit Device(const Problem &q) : p(q), a(q.A.bits, 1), b(q.B.bits, 1), c(q.C.bits, 1) {
    CUDA_OK(cudaMalloc(&scalars, 16));
  }
  ~Device() { cudaFree(scalars); }
  void reset() const {
    CUDA_OK(cudaMemcpy(c.ptr, p.C.bits.data(), p.C.bits.size() * 8, cudaMemcpyHostToDevice));
  }
  residuum_status call(residuum_handle h, double alpha, double beta, bool device = false) const {
    const double host[2] = {alpha, beta};
    if (device)
      CUDA_OK(cudaMemcpy(scalars, host, 16, cudaMemcpyHostToDevice));
    OK(residuum_set_pointer_mode(h, device ? RESIDUUM_POINTER_MODE_DEVICE
                                           : RESIDUUM_POINTER_MODE_HOST));
    const double *x = device ? scalars : host;
    return residuum_dgemm(h, RESIDUUM_OP_N, RESIDUUM_OP_T, p.m, p.n, p.k, x, a.ptr, p.A.ld, b.ptr,
                          p.B.ld, x + 1, c.ptr, p.C.ld);
  }
  std::vector<uint64_t> read() const {
    CUDA_OK(cudaDeviceSynchronize());
    return c.read();
  }
};

static void test_struct_sizes(residuum_handle h) {
  residuum_contract c = RESIDUUM_CONTRACT_INIT;
  c.accuracy = RESIDUUM_ACCURACY_BOUNDED;
  c.rtol = 1e-15;
  c.allow_native_fallback = 0;
  OK(residuum_set_contract(h, &c));
  // An old caller without the last fields: they get their defaults.
  c.struct_size = offsetof(residuum_contract, workspace_limit);
  c.workspace_limit = 77;
  OK(residuum_set_contract(h, &c));
  residuum_contract r;
  r.struct_size = sizeof r;
  OK(residuum_get_contract(h, &r));
  REQUIRE(r.accuracy == RESIDUUM_ACCURACY_BOUNDED && r.rtol == 1e-15 && r.workspace_limit == 0 &&
          r.allow_native_fallback == 1 && r.struct_size == sizeof r);
  // A newer caller: fine if what we do not know is zero.
  struct {
    residuum_contract c;
    uint64_t future[2];
  } big{RESIDUUM_CONTRACT_INIT, {0, 0}};
  big.c.struct_size = sizeof big;
  OK(residuum_set_contract(h, &big.c));
  big.future[1] = 1;
  REQUIRE(residuum_set_contract(h, &big.c) == RESIDUUM_STATUS_INVALID_VALUE);
  c.struct_size = 0;
  REQUIRE(residuum_set_contract(h, &c) == RESIDUUM_STATUS_INVALID_VALUE);
  // Output: never past the size the caller gave, zeros in what we do not know.
  std::memset(&big, 0x5a, sizeof big);
  big.c.struct_size = sizeof big;
  OK(residuum_get_contract(h, &big.c));
  REQUIRE(!big.future[0] && !big.future[1] && big.c.struct_size == sizeof big);
  std::memset(&r, 0x5a, sizeof r);
  r.struct_size = offsetof(residuum_contract, rtol);
  OK(residuum_get_contract(h, &r));
  uint64_t canary;
  std::memcpy(&canary, &r.rtol, 8);
  REQUIRE(canary == 0x5a5a5a5a5a5a5a5aull && r.accuracy == RESIDUUM_ACCURACY_NATIVE_LEVEL);
  for (double t : {-1.0, double(NAN), double(INFINITY)}) {
    c = RESIDUUM_CONTRACT_INIT;
    c.accuracy = RESIDUUM_ACCURACY_BOUNDED;
    c.atol = t;
    REQUIRE(residuum_set_contract(h, &c) == RESIDUUM_STATUS_INVALID_VALUE);
  }
  c = RESIDUUM_CONTRACT_INIT;
  c.accuracy = 9;
  REQUIRE(residuum_set_contract(h, &c) == RESIDUUM_STATUS_INVALID_VALUE);
  OK(residuum_get_contract(h, &(r = {sizeof r})));
  REQUIRE(r.accuracy == RESIDUUM_ACCURACY_NATIVE_LEVEL); // failures change nothing
  c = RESIDUUM_CONTRACT_INIT;
  OK(residuum_set_contract(h, &c));
  printf("PASS struct_size: shorter, equal, longer with zero and nonzero tail; canaries\n");
}

// Every row of the alpha/beta table, host and device scalars, ordinary and fixed plan.
static void test_scalars(residuum_handle h) {
  const double rows[][2] = {{1, 0},    {-2.5, 0}, {0.3, 1}, {0.3, -1.7}, {0, 0},     {0, 1},
                            {0, -2.5}, {-0., .5}, {1, -0.}, {NAN, 0},    {1, INFINITY}};
  int count = 0;
  for (auto &sh : {std::array{33, 65, 70}, std::array{130, 40, 129}, std::array{1, 1, 3}}) {
    const Problem p(sh[0], sh[1], sh[2], 10 + sh[0]);
    Device d(p);
    OK(d.call(h, 1, 0));
    residuum_plan plan;
    OK(residuum_get_plan(h, &plan));
    const residuum_plan_info base = info_of(h);
    const DgemmPlan ref{M1Variant::V0, base.moduli, base.bits_a, base.bits_b};
    for (auto &r : rows)
      for (bool fixed : {false, true})
        for (bool device : {false, true}) {
          OK(residuum_set_plan(h, fixed ? plan : nullptr));
          d.reset();
          OK(d.call(h, r[0], r[1], device));
          std::vector<uint64_t> want = expected_c(ref, 'N', 'T', p.m, p.n, p.k, r[0], p.A, p.B,
                                                  r[1], p.C);
          if (fixed && device && r[0] == 0) { // no shortcut: the general formula
            const auto T = expected_c(ref, 'N', 'T', p.m, p.n, p.k, 1, p.A, p.B, 0, p.C);
            const Epilogue e = make_epilogue(r[0], r[1]);
            for (int j = 0; j < p.n; ++j)
              for (int i = 0; i < p.m; ++i) {
                const size_t at = size_t(i + j * p.C.ld);
                want[at] = epilogue_apply_host(e, T[at], p.C.bits[at]);
              }
          }
          compare_c(d.read(), want, "scalars", p.m, p.n, p.k);
          ++count;
        }
    OK(residuum_set_plan(h, nullptr));
    OK(residuum_plan_destroy(plan));
  }
  // alpha = 0: A and B may be NULL, also with device scalars and without a plan.
  const Problem p(20, 30, 40, 1);
  Device d(p);
  const double x[2] = {0, 0.5};
  CUDA_OK(cudaMemcpy(d.scalars, x, 16, cudaMemcpyHostToDevice));
  OK(residuum_set_pointer_mode(h, RESIDUUM_POINTER_MODE_DEVICE));
  residuum_budget budget;
  OK(residuum_get_budget(h, &budget));
  REQUIRE(budget == RESIDUUM_BUDGET_PERFORMANCE);
  OK(residuum_set_budget(h, RESIDUUM_BUDGET_BACKGROUND));
  REQUIRE(residuum_set_budget(h, residuum_budget(3)) == RESIDUUM_STATUS_INVALID_VALUE);
  OK(residuum_get_budget(h, &budget));
  REQUIRE(budget == RESIDUUM_BUDGET_BACKGROUND);
  OK(residuum_set_budget(h, RESIDUUM_BUDGET_PERFORMANCE));
  OK(residuum_dgemm(h, RESIDUUM_OP_N, RESIDUUM_OP_T, 20, 30, 40, d.scalars, nullptr, p.A.ld,
                    nullptr, p.B.ld, d.scalars + 1, d.c.ptr, p.C.ld));
  compare_c(d.read(), expected_c(DgemmPlan{}, 'N', 'T', 20, 30, 40, 0, p.A, p.B, 0.5, p.C),
            "alpha 0", 20, 30, 40);
  REQUIRE(info_of(h).path == RESIDUUM_PATH_TRIVIAL);
  OK(residuum_set_pointer_mode(h, RESIDUUM_POINTER_MODE_HOST));
  printf("PASS alpha/beta table: host and device scalars, ordinary and fixed plan (%d calls)\n",
         count);
}

static void test_errors(residuum_handle h) {
  Problem p(40, 50, 60, 5), nan = p, wild(40, 50, 60, 6);
  nan.A.set(3, 4, NAN);
  std::mt19937_64 rng(3);
  std::normal_distribution<double> g;
  // Far too wide a range for any plan, in too many elements to repair. Both operands: a uniform B would leave every
  // product dominated by the largest element of the row, which is provable.
  for (int j = 0; j < 60; ++j) {
    for (int i = 0; i < 40; ++i)
      wild.A.set(i, j, std::exp(40 * g(rng)) * 1.1);
    for (int i = 0; i < 50; ++i)
      wild.B.set(i, j, std::exp(40 * g(rng)) * 1.1);
  }
  residuum_contract strict = RESIDUUM_CONTRACT_INIT, normal = strict, tiny = strict;
  strict.allow_native_fallback = 0;
  tiny.allow_native_fallback = 0;
  tiny.workspace_limit = 1;
  Device d(p), dn(nan), dw(wild);
  OK(residuum_set_contract(h, &strict));
  for (Device *x : {&dn, &dw}) {
    const residuum_status s = x->call(h, 1, 0.5);
    if (s != RESIDUUM_STATUS_CONTRACT_UNSATISFIABLE)
      fprintf(stderr, "%s: %s, moduli %d, outliers %d, windows %d\n", x == &dn ? "NaN" : "wide",
              residuum_status_string(s), info_of(h).moduli, info_of(h).outliers, info_of(h).windows);
    REQUIRE(s == RESIDUUM_STATUS_CONTRACT_UNSATISFIABLE);
    compare_c(x->read(), x->p.C.bits, "unsatisfiable", 40, 50, 60);
    OK(d.call(h, 1, 0.5)); // the handle still works
    compare_c(d.read(), p.want(h, 1, 0.5), "after an error", 40, 50, 60);
    d.reset();
  }
  OK(residuum_set_contract(h, &tiny));
  REQUIRE(d.call(h, 1, 0.5) == RESIDUUM_STATUS_CONTRACT_UNSATISFIABLE);
  compare_c(d.read(), p.C.bits, "workspace", 40, 50, 60);
  OK(residuum_set_contract(h, &normal));
  OK(dn.call(h, 1, 0.5));
  REQUIRE(info_of(h).path == RESIDUUM_PATH_NATIVE &&
          info_of(h).fallback_reason == RESIDUUM_REASON_NON_FINITE &&
          diag_of(h).contract_proved == 0);
  // Positions of bad arguments, each followed by a good call.
  const double one = 1, zero = 0;
  auto raw = [&](int ta, int tb, int64_t m, int64_t n, int64_t k, const double *al,
                 const double *A, int64_t lda, const double *B, int64_t ldb, const double *be,
                 double *C, int64_t ldc) {
    return residuum_dgemm(h, residuum_op(ta), residuum_op(tb), m, n, k, al, A, lda, B, ldb, be, C,
                          ldc);
  };
  auto *A = d.a.ptr, *B = d.b.ptr, *C = d.c.ptr;
  const int64_t la = p.A.ld, lb = p.B.ld, lc = p.C.ld;
  int position = 0, count = 0;
  auto expect = [&](int want, residuum_status s) {
    REQUIRE(s == RESIDUUM_STATUS_INVALID_VALUE);
    position = last_param(h);
    REQUIRE(position == want);
    // Nothing of the good call before it is left.
    REQUIRE(info_of(h).path == RESIDUUM_PATH_NONE && info_of(h).moduli == 0);
    const residuum_diagnostics g = diag_of(h);
    REQUIRE(g.path == RESIDUUM_PATH_NONE && !g.contract_proved && !g.contract_estimated && g.total_ms == 0);
    residuum_plan stale;
    REQUIRE(residuum_get_plan(h, &stale) == RESIDUUM_STATUS_INVALID_VALUE && !stale);
    OK(raw(0, 1, 40, 50, 60, &one, A, la, B, lb, &zero, C, lc));
    ++count;
  };
  expect(1, raw(7, 1, 40, 50, 60, &one, A, la, B, lb, &zero, C, lc));
  expect(2, raw(0, -1, 40, 50, 60, &one, A, la, B, lb, &zero, C, lc));
  expect(3, raw(0, 1, -1, 50, 60, &one, A, la, B, lb, &zero, C, lc));
  expect(4, raw(0, 1, 40, -1, 60, &one, A, la, B, lb, &zero, C, lc));
  expect(5, raw(0, 1, 40, 50, -1, &one, A, la, B, lb, &zero, C, lc));
  expect(6, raw(0, 1, 40, 50, 60, nullptr, A, la, B, lb, &zero, C, lc));
  expect(7, raw(0, 1, 40, 50, 60, &one, nullptr, la, B, lb, &zero, C, lc));
  expect(8, raw(0, 1, 40, 50, 60, &one, A, 39, B, lb, &zero, C, lc));
  expect(9, raw(0, 1, 40, 50, 60, &one, A, la, nullptr, lb, &zero, C, lc));
  expect(10, raw(0, 1, 40, 50, 60, &one, A, la, B, 49, &zero, C, lc));
  expect(11, raw(0, 1, 40, 50, 60, &one, A, la, B, lb, nullptr, C, lc));
  expect(12, raw(0, 1, 40, 50, 60, &one, A, la, B, lb, &zero, nullptr, lc));
  expect(13, raw(0, 1, 40, 50, 60, &one, A, la, B, lb, &zero, C, 39));
  // A fixed plan for another shape; a range that cannot be encoded.
  OK(d.call(h, 1, 0));
  residuum_plan plan;
  OK(residuum_get_plan(h, &plan));
  OK(residuum_set_plan(h, plan));
  REQUIRE(raw(0, 1, 40, 49, 60, &one, A, la, B, lb, &zero, C, lc) == RESIDUUM_STATUS_INVALID_VALUE);
  OK(residuum_set_contract(h, &strict));
  dw.reset();
  OK(dw.call(h, 1, 0.5)); // not provable, nobody waits: C stays
  REQUIRE(diag_of(h).contract_proved == 0);
  compare_c(dw.read(), wild.C.bits, "fixed, strict", 40, 50, 60);
  OK(residuum_set_plan(h, nullptr));
  OK(residuum_plan_destroy(plan));
  residuum_prepared q;
  REQUIRE(residuum_prepare(h, RESIDUUM_ROLE_A, RESIDUUM_OP_N, 40, 60, dw.a.ptr, la, &q) ==
              RESIDUUM_STATUS_CONTRACT_UNSATISFIABLE && !q);
  OK(residuum_set_contract(h, &normal));
  printf("PASS errors: C unchanged when unsatisfiable, %d bad positions, handle usable after "
         "each\n", count);
}

static void test_prepared(residuum_handle h) {
  const Problem p(120, 90, 150, 8);
  Device d(p);
  const double one = 1, beta = 0.5;
  residuum_prepared a, b;
  OK(residuum_prepare(h, RESIDUUM_ROLE_A, RESIDUUM_OP_N, 120, 150, d.a.ptr, p.A.ld, &a));
  OK(residuum_prepare(h, RESIDUUM_ROLE_B, RESIDUUM_OP_T, 90, 150, d.b.ptr, p.B.ld, &b));
  for (int mask : {1, 2, 3}) {
    d.reset();
    OK(residuum_dgemm_prepared(h, RESIDUUM_OP_N, RESIDUUM_OP_T, 120, 90, 150, &one,
                               mask & 1 ? a : nullptr, d.a.ptr, p.A.ld, mask & 2 ? b : nullptr,
                               d.b.ptr, p.B.ld, &beta, d.c.ptr, p.C.ld));
    REQUIRE(info_of(h).prepared == mask);
    compare_c(d.read(), p.want(h, 1, 0.5), "prepared", 120, 90, 150);
  }
  REQUIRE(residuum_dgemm_prepared(h, RESIDUUM_OP_N, RESIDUUM_OP_T, 120, 90, 150, &one, b,
                                  nullptr, 0, nullptr, d.b.ptr, p.B.ld, &beta, d.c.ptr,
                                  p.C.ld) == RESIDUUM_STATUS_INVALID_VALUE);
  REQUIRE(last_param(h) == 7);
  OK(residuum_release(h, a));
  OK(residuum_release(h, b));
  printf("PASS prepared operands\n");
}

static void test_graph(residuum_handle h) {
  cudaStream_t s;
  CUDA_OK(cudaStreamCreate(&s));
  OK(residuum_set_stream(h, s));
  for (bool device : {false, true}) {
    Problem p(130, 70, 200, 40);
    Device d(p);
    OK(d.call(h, 1, 0));
    residuum_plan plan;
    OK(residuum_get_plan(h, &plan));
    const residuum_plan_info used = info_of(h);
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    const double x[2] = {-2.5, 0.5};
    CUDA_OK(cudaMemcpy(d.scalars, x, 16, cudaMemcpyHostToDevice));
    const double *at = device ? d.scalars : x;
    auto call = [&] {
      return residuum_dgemm(h, RESIDUUM_OP_N, RESIDUUM_OP_T, 130, 70, 200, at, d.a.ptr, p.A.ld,
                            d.b.ptr, p.B.ld, at + 1, d.c.ptr, p.C.ld);
    };
    OK(residuum_set_pointer_mode(h, device ? RESIDUUM_POINTER_MODE_DEVICE
                                           : RESIDUUM_POINTER_MODE_HOST));
    OK(residuum_set_plan(h, plan));
    OK(residuum_reserve(h));
    OK(residuum_set_plan(h, nullptr));
    CUDA_OK(cudaStreamSynchronize(s));
    CUDA_OK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
    REQUIRE(call() == RESIDUUM_STATUS_NOT_SUPPORTED); // an ordinary call waits
    OK(residuum_set_plan(h, plan));
    OK(call());
    REQUIRE(call() == RESIDUUM_STATUS_ALLOC_FAILED); // one reserve per call
    REQUIRE(info_of(h).path == RESIDUUM_PATH_NONE);  // the last call failed
    CUDA_OK(cudaStreamEndCapture(s, &graph));
    CUDA_OK(cudaGraphInstantiate(&exec, graph, 0));
    for (int i = 0; i < 10; ++i) {
      p = Problem(130, 70, 200, 50 + i);
      double now[2] = {x[0], x[1]};
      if (device && i % 2) { // device scalars may change between replays
        now[0] = 1, now[1] = 0;
      }
      CUDA_OK(cudaMemcpy(d.scalars, now, 16, cudaMemcpyHostToDevice));
      CUDA_OK(cudaMemcpy(d.a.ptr, p.A.bits.data(), p.A.bits.size() * 8, cudaMemcpyHostToDevice));
      CUDA_OK(cudaMemcpy(d.b.ptr, p.B.bits.data(), p.B.bits.size() * 8, cudaMemcpyHostToDevice));
      d.reset();
      CUDA_OK(cudaGraphLaunch(exec, s));
      CUDA_OK(cudaStreamSynchronize(s));
      compare_c(d.read(), p.want(used, now[0], now[1]), "graph", 130, 70, 200);
    }
    OK(residuum_set_plan(h, nullptr));
    OK(residuum_plan_destroy(plan));
    CUDA_OK(cudaGraphExecDestroy(exec));
    CUDA_OK(cudaGraphDestroy(graph));
  }
  OK(residuum_set_stream(h, nullptr));
  OK(residuum_set_pointer_mode(h, RESIDUUM_POINTER_MODE_HOST));
  CUDA_OK(cudaStreamDestroy(s));
  printf("PASS graph capture with a fixed plan: 2 x 10 replays, device scalars changed in "
         "between; ordinary calls refused\n");
}

// The SmallProblem rule through the C interface; the numbers are made up.
static void test_tuning(residuum_handle h) {
  const char *path = "test_api_tuning.txt";
  cudaDeviceProp gpu;
  CUDA_OK(cudaGetDeviceProperties(&gpu, 0));
  const char *device = gpu.name;
  auto write = [&](const char *name, const char *last) {
    FILE *f = fopen(path, "w");
    REQUIRE(f);
    fprintf(f, "residuum-tuning 1\n# comment\ndevice %s\nversion 0.0.0\nours_ms 1 0 0\n%s\n",
            name, last);
    fclose(f);
  };
  const Problem p(40, 50, 60, 5);
  const Device d(p);
  auto path_of = [&](int *reason) {
    d.reset();
    OK(d.call(h, 1, 0));
    *reason = info_of(h).fallback_reason;
    return info_of(h).path;
  };
  int reason;
  write(device, "native_ms 0.5 1e-9"); // the fixed cost of ours decides
  OK(residuum_load_tuning(h, path));
  REQUIRE(path_of(&reason) == RESIDUUM_PATH_NATIVE && reason == RESIDUUM_REASON_SMALL_PROBLEM);
  residuum_contract c = RESIDUUM_CONTRACT_INIT;
  c.accuracy = RESIDUUM_ACCURACY_FAST_FP64; // promises more than native
  OK(residuum_set_contract(h, &c));
  REQUIRE(path_of(&reason) == RESIDUUM_PATH_EMULATED);
  c = RESIDUUM_CONTRACT_INIT;
  c.allow_native_fallback = 0;
  OK(residuum_set_contract(h, &c));
  REQUIRE(path_of(&reason) == RESIDUUM_PATH_EMULATED);
  c = RESIDUUM_CONTRACT_INIT;
  OK(residuum_set_contract(h, &c));
  write(device, "native_ms 2 1e-9");
  OK(residuum_load_tuning(h, path));
  REQUIRE(path_of(&reason) == RESIDUUM_PATH_EMULATED);
  // Refused files, after each of which the rule is off.
  for (int i = 0; i < 4; ++i) {
    write(device, "native_ms 0.5 1e-9");
    OK(residuum_load_tuning(h, path));
    write(i == 0 ? "another GPU" : device, i == 1 ? "native_ms 0.5" : i == 2 ? "native_ms 0.5 -1"
                                                                            : "native_ms 0.5 1e-9");
    const char *name = i == 3 ? "no such file" : path;
    REQUIRE(residuum_load_tuning(h, name) ==
            (i == 0 ? RESIDUUM_STATUS_NOT_SUPPORTED : RESIDUUM_STATUS_INVALID_VALUE));
    REQUIRE(path_of(&reason) == RESIDUUM_PATH_EMULATED);
  }
  write(device, "native_ms 0.5 1e-9");
  OK(residuum_load_tuning(h, path));
  OK(residuum_load_tuning(h, nullptr));
  REQUIRE(path_of(&reason) == RESIDUUM_PATH_EMULATED);
  remove(path);
  printf("PASS tuning file: small problems go native, wrong files are refused\n");
}
// A call that returns early must not report the stage times of the one before it.
static void test_early_batch(residuum_handle h) {
  double *x, one = 1;
  OK(cudaMalloc(&x, 2 * 64 * 64 * 8));
  OK(cudaMemset(x, 0, 2 * 64 * 64 * 8));
  auto batch = [&](int64_t k) {
    OK(residuum_dgemm_strided_batched(h, RESIDUUM_OP_N, RESIDUUM_OP_N, 32, 32, k, &one, x, 32, 0, x,
                                      64, 0, &one, x + 64 * 64, 32, 32 * 32, 2));
    return diag_of(h).total_ms;
  };
  REQUIRE(batch(32) > 0);
  REQUIRE(batch(0) == 0); // beta = 1: nothing to do
  cudaFree(x);
  printf("PASS no stage times for a batch that returns early\n");
}
int main() {
  residuum_handle h;
  OK(residuum_create(&h, 0));
  test_struct_sizes(h);
  test_scalars(h);
  test_errors(h);
  test_prepared(h);
  test_graph(h);
  test_tuning(h);
  test_early_batch(h);
  OK(residuum_destroy(h));
  printf("ALL TASK 21 TESTS PASSED\n");
}
