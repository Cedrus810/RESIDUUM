// An ordinary cuBLAS program that knows nothing about residuum. test.sh runs it with and
// without the preload and compares the files.
//   client OUT      writes OUT.same (results that must not depend on the preload: Inf/NaN,
//                   graph capture, cuBLAS emulation, alpha = 0, bad arguments) and
//                   OUT.free (finite data; each is checked here against 113-bit sums)
// Prints the number of valid, nonempty Dgemm and Zgemm calls it made, without complex batches.
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <random>
#include <string>
#include <thread>
#include <vector>
#define REQUIRE(x)                                                             \
  do {                                                                         \
    if (!(x)) {                                                                \
      fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x);             \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)
static std::atomic<int> calls{0};
struct Buffer {
  double *p;
  size_t n;
  explicit Buffer(const std::vector<double> &h) : n(h.size()) {
    REQUIRE(!cudaMalloc(reinterpret_cast<void **>(&p), n * 8));
    REQUIRE(!cudaMemcpy(p, h.data(), n * 8, cudaMemcpyHostToDevice));
  }
  std::vector<double> read() const {
    std::vector<double> h(n);
    REQUIRE(!cudaDeviceSynchronize() && !cudaMemcpy(h.data(), p, n * 8, cudaMemcpyDeviceToHost));
    return h;
  }
  ~Buffer() { cudaFree(p); }
};
struct Problem { // op(A) = A^T, op(B) = B, padded
  int m, n, k, lda = k + 3, ldb = k + 1, ldc = m + 2;
  std::vector<double> A, B, C;
  Problem(int m, int n, int k, int seed) : m(m), n(n), k(k) {
    std::mt19937_64 rng{uint64_t(seed)};
    std::uniform_real_distribution<double> u(-1, 1);
    A.resize(size_t(lda * m)), B.resize(size_t(ldb * n)), C.resize(size_t(ldc * n));
    for (auto *x : {&A, &B, &C})
      for (double &v : *x)
        v = u(rng);
  }
  // |D - (alpha A^T B + beta C)| within the classical bound (sampled); padding untouched.
  void check(const std::vector<double> &D, double alpha, double beta) const {
    const double g = (k + 3) * 0x1p-53 / (1 - (k + 3) * 0x1p-53);
    for (int j = 0; j < n; ++j)
      for (int i = 0; i < ldc; ++i) {
        const double d = D[size_t(i + j * ldc)], c = C[size_t(i + j * ldc)];
        if (i >= m) {
          REQUIRE(d == c);
          continue;
        }
        if ((i + j) % 5)
          continue; // a fifth of the elements is enough to see a wrong path
        __float128 sum = __float128(beta) * c, abs = std::fabs(beta * c);
        for (int h = 0; h < k; ++h) {
          const __float128 t = __float128(alpha) * A[size_t(h + i * lda)] * B[size_t(h + j * ldb)];
          sum += t, abs += t < 0 ? -t : t;
        }
        const __float128 e = sum - d;
        REQUIRE((e < 0 ? -e : e) <= abs * g);
      }
  }
};
static cublasStatus_t gemm(cublasHandle_t q, const Problem &p, const double *alpha, const Buffer &A,
                           const Buffer &B, const double *beta, const Buffer &C, bool wide = false,
                           bool ex = false) {
  ++calls;
  if (ex)
    return wide ? cublasGemmEx_64(q, CUBLAS_OP_T, CUBLAS_OP_N, p.m, p.n, p.k, alpha, A.p, CUDA_R_64F,
                                  p.lda, B.p, CUDA_R_64F, p.ldb, beta, C.p, CUDA_R_64F, p.ldc,
                                  CUBLAS_COMPUTE_64F, CUBLAS_GEMM_DEFAULT)
                : cublasGemmEx(q, CUBLAS_OP_T, CUBLAS_OP_N, p.m, p.n, p.k, alpha, A.p, CUDA_R_64F,
                               p.lda, B.p, CUDA_R_64F, p.ldb, beta, C.p, CUDA_R_64F, p.ldc,
                               CUBLAS_COMPUTE_64F, CUBLAS_GEMM_DEFAULT);
  return wide ? cublasDgemm_64(q, CUBLAS_OP_T, CUBLAS_OP_N, p.m, p.n, p.k, alpha, A.p, p.lda, B.p,
                               p.ldb, beta, C.p, p.ldc)
              : cublasDgemm(q, CUBLAS_OP_T, CUBLAS_OP_N, p.m, p.n, p.k, alpha, A.p, p.lda, B.p,
                            p.ldb, beta, C.p, p.ldc);
}
struct Readable { // of a handle
  cudaStream_t s;
  cublasPointerMode_t p;
  cublasAtomicsMode_t a;
  cublasMath_t m;
  cublasEmulationStrategy_t e;
  int sm;
  explicit Readable(cublasHandle_t q) {
    REQUIRE(!cublasGetStream(q, &s) && !cublasGetPointerMode(q, &p) && !cublasGetAtomicsMode(q, &a) &&
            !cublasGetMathMode(q, &m) && !cublasGetEmulationStrategy(q, &e) &&
            !cublasGetSmCountTarget(q, &sm));
  }
  bool operator==(const Readable &) const = default;
};
// Complex: op(A) = A^H, op(B) = B, padded; pairs of doubles.
struct Complex {
  __float128 re, im;
  Complex operator*(const Complex &o) const { return {re * o.re - im * o.im, re * o.im + im * o.re}; }
};
struct ComplexProblem {
  int m, n, k, lda = k + 2, ldb = k + 1, ldc = m + 3;
  std::vector<double> A, B, C;
  ComplexProblem(int m, int n, int k, int seed) : m(m), n(n), k(k) {
    std::mt19937_64 rng{uint64_t(seed)};
    std::uniform_real_distribution<double> u(-1, 1);
    A.resize(size_t(2 * lda * m)), B.resize(size_t(2 * ldb * n)), C.resize(size_t(2 * ldc * n));
    for (auto *x : {&A, &B, &C})
      for (double &v : *x)
        v = u(rng);
  }
  static Complex at(const std::vector<double> &x, int i) { return {x[size_t(2 * i)], x[size_t(2 * i + 1)]}; }
  // Every fifth element, bound k + 6 rounded operations, magnitudes by |re| + |im|.
  void check(const std::vector<double> &D, const double *alpha, const double *beta) const {
    const auto size = [](const Complex &z) { return std::fabs(double(z.re)) + std::fabs(double(z.im)); };
    const Complex a{alpha[0], alpha[1]}, b{beta[0], beta[1]};
    for (int j = 0; j < n; ++j)
      for (int i = 0; i < ldc; ++i) {
        const Complex d = at(D, i + j * ldc), c = at(C, i + j * ldc);
        if (i >= m) {
          REQUIRE(d.re == c.re && d.im == c.im);
          continue;
        }
        if ((i + j) % 5)
          continue;
        Complex sum{0, 0};
        double abs = 0;
        for (int h = 0; h < k; ++h) {
          Complex x = at(A, h + i * lda);
          x.im = -x.im;
          const Complex y = at(B, h + j * ldb), t = x * y;
          sum = {sum.re + t.re, sum.im + t.im}, abs += size(x) * size(y);
        }
        const Complex p = a * sum, r = b * c;
        abs = abs * size(a) + size(r);
        const double e = std::fmax(std::fabs(double(p.re + r.re - d.re)), std::fabs(double(p.im + r.im - d.im)));
        REQUIRE(e <= abs * (k + 6) * 0x1p-53);
      }
  }
};
static cublasStatus_t gemm(cublasHandle_t q, const ComplexProblem &p, const double *alpha, const Buffer &A,
                           const Buffer &B, const double *beta, const Buffer &C, bool wide = false,
                           bool ex = false) {
  ++calls;
  const auto z = [](const double *x) { return reinterpret_cast<const cuDoubleComplex *>(x); };
  auto *c = reinterpret_cast<cuDoubleComplex *>(C.p);
  constexpr auto T = CUBLAS_OP_C, N = CUBLAS_OP_N;
  constexpr auto Z = CUDA_C_64F;
  if (ex)
    return wide ? cublasGemmEx_64(q, T, N, p.m, p.n, p.k, alpha, A.p, Z, p.lda, B.p, Z, p.ldb, beta, c, Z,
                                  p.ldc, CUBLAS_COMPUTE_64F, CUBLAS_GEMM_DEFAULT)
                : cublasGemmEx(q, T, N, p.m, p.n, p.k, alpha, A.p, Z, p.lda, B.p, Z, p.ldb, beta, c, Z,
                               p.ldc, CUBLAS_COMPUTE_64F, CUBLAS_GEMM_DEFAULT);
  return wide ? cublasZgemm_64(q, T, N, p.m, p.n, p.k, z(alpha), z(A.p), p.lda, z(B.p), p.ldb, z(beta), c, p.ldc)
              : cublasZgemm(q, T, N, p.m, p.n, p.k, z(alpha), z(A.p), p.lda, z(B.p), p.ldb, z(beta), c, p.ldc);
}
static void append(std::vector<double> &out, const std::vector<double> &x) {
  out.insert(out.end(), x.begin(), x.end());
}
static void save(const std::string &path, const std::vector<double> &x) {
  FILE *f = fopen(path.c_str(), "wb");
  REQUIRE(f && fwrite(x.data(), 8, x.size(), f) == x.size() && !fclose(f));
}

int main(int argc, char **argv) {
  REQUIRE(argc == 2);
  std::vector<double> same, loose;
  cublasHandle_t q;
  cudaStream_t s;
  REQUIRE(!cublasCreate(&q) && !cudaStreamCreate(&s));
  const double one = 1, zero = 0, a = .3, b = -1.7;
  const Problem p(300, 200, 250, 1);
  const Buffer A(p.A), B(p.B);
  Problem bad = p;
  bad.A[7] = NAN, bad.B[999] = INFINITY;
  const Buffer Ax(bad.A), Bx(bad.B), scalars({a, b});

  // Finite data: both functions and widths, both pointer modes, another stream, all handle settings kept.
  for (int i = 0; i < 16; ++i) {
    const bool wide = i & 1, device = i & 2, other = i & 4, ex = i & 8;
    REQUIRE(!cublasSetStream(q, other ? s : nullptr));
    REQUIRE(!cublasSetPointerMode(q, device ? CUBLAS_POINTER_MODE_DEVICE : CUBLAS_POINTER_MODE_HOST));
    REQUIRE(!cublasSetAtomicsMode(q, other ? CUBLAS_ATOMICS_ALLOWED : CUBLAS_ATOMICS_NOT_ALLOWED));
    REQUIRE(!cublasSetMathMode(q, wide ? CUBLAS_TF32_TENSOR_OP_MATH : CUBLAS_DEFAULT_MATH));
    const Readable before(q);
    const Buffer C(p.C);
    REQUIRE(!gemm(q, p, device ? scalars.p : &a, A, B, device ? scalars.p + 1 : &b, C, wide, ex));
    REQUIRE(before == Readable(q));
    const auto D = C.read();
    p.check(D, a, b);
    append(loose, D);
  }
  REQUIRE(!cublasSetPointerMode(q, CUBLAS_POINTER_MODE_HOST) &&
          !cublasSetMathMode(q, CUBLAS_DEFAULT_MATH));
  // Strided batches of 1 and 3 members, through all four functions.
  for (int i = 0; i < 8; ++i) {
    const int members = i & 1 ? 3 : 1;
    std::vector<Problem> x;
    std::vector<double> hA, hB, hC;
    for (int t = 0; t < members; ++t) {
      x.emplace_back(150, 90, 120, 20 + t);
      append(hA, x[size_t(t)].A), append(hB, x[size_t(t)].B), append(hC, x[size_t(t)].C);
    }
    const Problem &y = x[0];
    const int64_t sa = int64_t(y.A.size()), sb = int64_t(y.B.size()), sc = int64_t(y.C.size());
    const Buffer X(hA), Y(hB), C(hC);
    ++calls;
    constexpr auto T = CUBLAS_OP_T, N = CUBLAS_OP_N;
    constexpr auto R = CUDA_R_64F;
    REQUIRE(!(i < 2   ? cublasDgemmStridedBatched(q, T, N, y.m, y.n, y.k, &a, X.p, y.lda, sa, Y.p,
                                                  y.ldb, sb, &b, C.p, y.ldc, sc, members)
              : i < 4 ? cublasDgemmStridedBatched_64(q, T, N, y.m, y.n, y.k, &a, X.p, y.lda, sa, Y.p,
                                                     y.ldb, sb, &b, C.p, y.ldc, sc, members)
              : i < 6 ? cublasGemmStridedBatchedEx(q, T, N, y.m, y.n, y.k, &a, X.p, R, y.lda, sa,
                                                   Y.p, R, y.ldb, sb, &b, C.p, R, y.ldc, sc, members,
                                                   CUBLAS_COMPUTE_64F, CUBLAS_GEMM_DEFAULT)
                      : cublasGemmStridedBatchedEx_64(q, T, N, y.m, y.n, y.k, &a, X.p, R, y.lda, sa,
                                                      Y.p, R, y.ldb, sb, &b, C.p, R, y.ldc, sc,
                                                      members, CUBLAS_COMPUTE_64F,
                                                      CUBLAS_GEMM_DEFAULT)));
    const auto D = C.read();
    for (int t = 0; t < members; ++t)
      x[size_t(t)].check({D.begin() + t * sc, D.begin() + (t + 1) * sc}, a, b);
    append(loose, D);
  }

  // Complex products: both functions and widths, both pointer modes. Then what belongs to
  // cuBLAS: a NaN, alpha = 0 (but not alpha = i), pedantic, bad arguments, batches.
  {
    const ComplexProblem z(150, 120, 130, 7);
    const Buffer X(z.A), Y(z.B);
    const double scalar[] = {.3, -.4, -1.7, .1}, i_unit[] = {0, 1}, none[] = {0, 0}, half[] = {.5, 0};
    const Buffer at(std::vector<double>(scalar, scalar + 4));
    for (int i = 0; i < 8; ++i) {
      const bool wide = i & 1, device = i & 2, ex = i & 4;
      REQUIRE(!cublasSetPointerMode(q, device ? CUBLAS_POINTER_MODE_DEVICE : CUBLAS_POINTER_MODE_HOST));
      const Readable before(q);
      const Buffer C(z.C);
      const double *s4 = device ? at.p : scalar;
      REQUIRE(!gemm(q, z, s4, X, Y, s4 + 2, C, wide, ex));
      REQUIRE(before == Readable(q));
      const auto D = C.read();
      z.check(D, scalar, scalar + 2);
      append(loose, D);
    }
    REQUIRE(!cublasSetPointerMode(q, CUBLAS_POINTER_MODE_HOST));
    {
      const Buffer C(z.C);
      REQUIRE(!gemm(q, z, i_unit, X, Y, half, C));
      const auto D = C.read();
      z.check(D, i_unit, half);
      append(loose, D);
    }
    ComplexProblem spoiled = z;
    spoiled.A[2 * 5 + 1] = NAN;
    const Buffer S(spoiled.A);
    const auto exact = [&](const Buffer &left, const double *alpha, const double *beta) {
      const Buffer C(z.C);
      REQUIRE(!gemm(q, z, alpha, left, Y, beta, C));
      append(same, C.read());
    };
    exact(S, scalar, scalar + 2);
    exact(S, none, half); // the operands are not read
    REQUIRE(!cublasSetMathMode(q, CUBLAS_PEDANTIC_MATH));
    exact(X, scalar, scalar + 2);
    REQUIRE(!cublasSetMathMode(q, CUBLAS_DEFAULT_MATH));
    const Buffer C(z.C);
    const auto *a2 = reinterpret_cast<const cuDoubleComplex *>(scalar);
    const auto c = [](double *x) { return reinterpret_cast<cuDoubleComplex *>(x); };
    append(same, {double(cublasZgemm(q, CUBLAS_OP_C, CUBLAS_OP_N, -1, z.n, z.k, a2, c(X.p), z.lda, c(Y.p),
                                     z.ldb, a2, c(C.p), z.ldc)),
                  double(cublasZgemm(q, CUBLAS_OP_C, CUBLAS_OP_N, z.m, z.n, z.k, nullptr, c(X.p), z.lda,
                                     c(Y.p), z.ldb, a2, c(C.p), z.ldc))});
    REQUIRE(!cublasZgemmStridedBatched(q, CUBLAS_OP_C, CUBLAS_OP_N, 70, 60, 50, a2, c(X.p), z.lda, 5, c(Y.p),
                                       z.ldb, 7, a2 + 1, c(C.p), 75, 75 * 60, 2));
    append(same, C.read());
  }

  // Must equal cuBLAS bit for bit.
  auto keep = [&](const Problem &x, const Buffer &X, const Buffer &Y, double alpha, double beta) {
    const Buffer C(x.C);
    REQUIRE(!gemm(q, x, &alpha, X, Y, &beta, C));
    append(same, C.read());
  };
  keep(bad, Ax, B, 1, 0);
  keep(bad, A, Bx, .3, -1.7);
  keep(p, Ax, Bx, 0, .5); // alpha = 0: the operands are not read
  REQUIRE(!cublasSetMathMode(q, CUBLAS_PEDANTIC_MATH));
  keep(p, A, B, 1, .5);
#ifdef TEST_EMULATION
  REQUIRE(!cublasSetMathMode(q, CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH));
  keep(p, A, B, 1, .5);
#endif
  REQUIRE(!cublasSetMathMode(q, CUBLAS_DEFAULT_MATH));
  { // GemmEx on binary32, and pedantic: not for residuum, not even logged
    const Buffer C(p.C);
    const float fone = 1, fzero = 0;
    REQUIRE(!cublasGemmEx(q, CUBLAS_OP_N, CUBLAS_OP_N, 64, 64, 64, &fone, A.p, CUDA_R_32F, 64, B.p,
                          CUDA_R_32F, 64, &fzero, C.p, CUDA_R_32F, 64, CUBLAS_COMPUTE_32F,
                          CUBLAS_GEMM_DEFAULT));
    append(same, C.read());
    REQUIRE(!cublasGemmEx(q, CUBLAS_OP_T, CUBLAS_OP_N, p.m, p.n, p.k, &a, A.p, CUDA_R_64F, p.lda,
                          B.p, CUDA_R_64F, p.ldb, &b, C.p, CUDA_R_64F, p.ldc,
                          CUBLAS_COMPUTE_64F_PEDANTIC, CUBLAS_GEMM_DEFAULT));
    append(same, C.read());
  }
  { // graph capture, replayed twice
    const Buffer C(p.C);
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    REQUIRE(!cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
    REQUIRE(!gemm(q, p, &a, A, B, &b, C));
    REQUIRE(!cudaStreamEndCapture(s, &graph) && !cudaGraphInstantiate(&exec, graph, 0));
    for (int i = 0; i < 2; ++i)
      REQUIRE(!cudaGraphLaunch(exec, s));
    append(same, C.read());
    REQUIRE(!cudaGraphExecDestroy(exec) && !cudaGraphDestroy(graph));
  }
  { // refused by cuBLAS with its own codes; empty products
    const Buffer C(p.C);
    auto raw = [&](cublasHandle_t h, int op, int m, int lda, const double *alpha) {
      return double(cublasDgemm(h, cublasOperation_t(op), CUBLAS_OP_N, m, p.n, p.k, alpha, A.p, lda,
                                B.p, p.ldb, &one, C.p, p.ldc));
    };
    append(same, {raw(nullptr, 1, p.m, p.lda, &one), raw(q, 7, p.m, p.lda, &one),
                  raw(q, 1, -1, p.lda, &one), raw(q, 1, p.m, p.k - 1, &one),
                  raw(q, 1, p.m, p.lda, nullptr), raw(q, 1, 0, p.lda, &one)});
    calls += 2; // the interposer cannot tell a null handle and a small lda from valid calls
    append(same, C.read());
  }
  // Handles come and go, often at the same address.
  for (int i = 0; i < 20; ++i) {
    cublasHandle_t h;
    REQUIRE(!cublasCreate(&h));
    const Problem x(40 + i, 30, 20, 50 + i);
    const Buffer X(x.A), Y(x.B), C(x.C);
    REQUIRE(!gemm(h, x, &one, X, Y, &zero, C));
    x.check(C.read(), 1, 0);
    REQUIRE(!cublasDestroy(h));
  }
  // 8 threads with their own handles, 2 more that share one.
  std::vector<std::thread> pool;
  cublasHandle_t common;
  REQUIRE(!cublasCreate(&common));
  for (int t = 0; t < 10; ++t)
    pool.emplace_back([&, t] {
      cublasHandle_t h = common;
      if (t < 8)
        REQUIRE(!cublasCreate(&h));
      const Problem x(100 + t, 90, 80, 100 + t);
      const Buffer X(x.A), Y(x.B), C(x.C);
      std::vector<double> first;
      for (int i = 0; i < 100; ++i) {
        REQUIRE(!gemm(h, x, &a, X, Y, &zero, C));
        const auto D = C.read();
        if (!i)
          x.check(D, a, 0);
        REQUIRE(!i || D == first);
        first = D;
      }
      if (t < 8)
        REQUIRE(!cublasDestroy(h));
    });
  for (auto &t : pool)
    t.join();
  REQUIRE(!cublasDestroy(common) && !cublasDestroy(q) && !cudaStreamDestroy(s));
  save(std::string(argv[1]) + ".same", same);
  save(std::string(argv[1]) + ".free", loose);
  printf("%d\n", calls.load());
}
