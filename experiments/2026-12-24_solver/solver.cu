// Does a program that is built on GEMM give a wrong result when GEMM is replaced? Everything
// runs on the GPU. Panels and triangular solves are native for every method; only the GEMM
// changes. References are double-double.
//   solver chol N NB GRADE    GP kernel + nugget, scaled D K D, D from 1 to 10^-GRADE
//   solver lu N NB WEIGHT     RBF collocation of a Poisson problem, boundary rows x 10^WEIGHT
//   solver network FILE SQUARINGS       master equation of a network from network.py
//   solver markov N BARRIER SQUARINGS   P^(2^SQUARINGS) of a double well, BARRIER in kT
#include "runtime/runtime.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cublasLt.h>
#include <cublas_v2.h>
#include <cusolverDn.h>
#include <functional>
#include <gemmul8.hpp>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <vector>
using namespace residuum;
#define OK(x)                                                                                      \
  do {                                                                                             \
    if (int rc_ = int(x)) {                                                                        \
      fprintf(stderr, "%s:%d rc=%d: %s\n", __FILE__, __LINE__, rc_, #x);                           \
      exit(1);                                                                                     \
    }                                                                                              \
  } while (0)
using std::string;
using std::vector;
struct Dev { // n doubles on the device
  double *p = nullptr;
  size_t n;
  explicit Dev(size_t n) : n(n) { OK(cudaMalloc(&p, n * 8)); }
  explicit Dev(const vector<double> &v) : Dev(v.size()) { put(v); }
  Dev(const Dev &) = delete;
  ~Dev() { cudaFree(p); }
  void put(const vector<double> &v) { OK(cudaMemcpy(p, v.data(), v.size() * 8, cudaMemcpyHostToDevice)); }
  void copy(const Dev &d) { OK(cudaMemcpy(p, d.p, n * 8, cudaMemcpyDeviceToDevice)); }
  vector<double> get() const {
    vector<double> v(n);
    OK(cudaMemcpy(v.data(), p, n * 8, cudaMemcpyDeviceToHost));
    return v;
  }
};
// ---- double-double
struct DD { double h, l; };
__host__ __device__ inline DD two_sum(double a, double b) {
  const double s = a + b, t = s - a;
  return {s, (a - (s - t)) + (b - t)};
}
__host__ __device__ inline DD quick(double a, double b) { const double s = a + b; return {s, b - (s - a)}; }
__host__ __device__ inline DD add(DD x, DD y) {
  DD s = two_sum(x.h, y.h), t = two_sum(x.l, y.l);
  s = quick(s.h, s.l + t.h);
  return quick(s.h, s.l + t.l);
}
__host__ __device__ inline DD mul(DD x, DD y) {
  const double p = x.h * y.h;
  return quick(p, fma(x.h, y.h, -p) + (x.h * y.l + x.l * y.h));
}
// r = b - A x, and |A||x| + |b| for the backward error.
__global__ void residual(int n, const double *A, const double *b, const double *xh, const double *xl,
                         double *r, double *s) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  DD t{b[i], 0};
  double q = fabs(b[i]);
  for (int k = 0; k < n; ++k) {
    const double a = A[i + size_t(k) * n];
    t = add(t, mul({-a, 0}, {xh[k], xl[k]}));
    q += fabs(a * xh[k]);
  }
  r[i] = t.h, s[i] = q;
}
__global__ void dd_square(int n, const double *Ah, const double *Al, double *Ch, double *Cl) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x, j = blockIdx.y;
  if (i >= n) return;
  DD t{0, 0};
  for (int k = 0; k < n; ++k) {
    const size_t a = i + size_t(k) * n, b = k + size_t(j) * n;
    t = add(t, mul({Ah[a], Al[a]}, {Ah[b], Al[b]}));
  }
  Ch[i + size_t(j) * n] = t.h, Cl[i + size_t(j) * n] = t.l;
}
// Rows of a stochastic matrix divided by their sums, in double-double; low == nullptr: the
// matrix is binary64. Sums of 64 columns, their sums, then every element on its own.
constexpr int kStrip = 64;
__global__ void strip_sums(int n, const double *X, const double *low, DD *part) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x, c = blockIdx.y;
  if (i >= n) return;
  DD s{0, 0};
  for (int j = c * kStrip; j < min(n, (c + 1) * kStrip); ++j) s = add(s, {X[i + size_t(j) * n], low ? low[i + size_t(j) * n] : 0});
  part[i + size_t(c) * n] = s;
}
__global__ void row_sums(int n, int strips, DD *part) { // into the first strip
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  DD s = part[i];
  for (int c = 1; c < strips; ++c) s = add(s, part[i + size_t(c) * n]);
  part[i] = s;
}
__global__ void divide_rows(int n, double *X, double *low, const DD *sum) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x, j = blockIdx.y;
  if (i >= n) return;
  const size_t e = i + size_t(j) * n;
  const DD s = sum[i], x{X[e], low ? low[e] : 0};
  const double q = x.h / s.h;
  const DD rest = add(x, mul({-q, 0}, s)), y = quick(q, rest.h / s.h);
  X[e] = y.h;
  if (low) low[e] = y.l;
}
__global__ void swap_rows(int cols, int nb, const int *piv, double *A, int lda) { // piv 1-based
  const int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= cols) return;
  double *a = A + size_t(j) * lda;
  for (int k = 0; k < nb; ++k) {
    const double t = a[k];
    a[k] = a[piv[k] - 1], a[piv[k] - 1] = t;
  }
}
// ---- the methods: C = alpha A op(B) + beta C
struct Gemm {
  virtual ~Gemm() = default;
  virtual void run(bool tb, int64_t m, int64_t n, int64_t k, double alpha, const double *A, int64_t lda,
                   const double *B, int64_t ldb, double beta, double *C, int64_t ldc) = 0;
  virtual string note() { return ""; }
};
struct Cublas : Gemm {
  cublasHandle_t h;
  explicit Cublas(bool emulate) {
    OK(cublasCreate(&h));
    if (emulate) {
      OK(cublasSetMathMode(h, CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH));
      OK(cublasSetEmulationStrategy(h, CUBLAS_EMULATION_STRATEGY_EAGER));
    } else
      OK(cublasSetMathMode(h, CUBLAS_DEFAULT_MATH));
  }
  ~Cublas() override { cublasDestroy(h); }
  void run(bool tb, int64_t m, int64_t n, int64_t k, double al, const double *A, int64_t la, const double *B,
           int64_t lb, double be, double *C, int64_t lc) override {
    OK(cublasDgemm(h, CUBLAS_OP_N, tb ? CUBLAS_OP_T : CUBLAS_OP_N, int(m), int(n), int(k), &al, A, int(la), B,
                   int(lb), &be, C, int(lc)));
  }
};
struct Ours : Gemm {
  runtime::Handle *h = nullptr;
  std::map<string, int> plans;
  int panels; // K in this many calls, each with scales of its own; the sum is rounded every time
  int64_t scaled; // runtime::Options::scaled_k, negative below -1: K / -scaled
  explicit Ours(int panels = 1, int64_t scaled = 0) : panels(panels), scaled(scaled) {
    OK(runtime::create(&h));
    if (const char *t = getenv("RESIDUUM_TUNING")) OK(runtime::load_tuning(h, t));
  }
  ~Ours() override { runtime::destroy(h); }
  void run(bool tb, int64_t m, int64_t n, int64_t k, double al, const double *A, int64_t la, const double *B,
           int64_t lb, double be, double *C, int64_t lc) override {
    if (panels > 1) {
      const int64_t w = k / panels;
      const int all = panels;
      panels = 1;
      for (int64_t p = 0; p < k; p += w)
        run(tb, m, n, std::min(w, k - p), al, A + p * la, la, tb ? B + p * lb : B + p, lb, p ? 1 : be, C, lc);
      panels = all;
      return;
    }
    OK(runtime::dgemm(h, nullptr, {}, 'N', tb ? 'T' : 'N', m, n, k, al, A, la, B, lb, be, C, lc,
                      {.scaled_k = scaled < -1 ? k / -scaled : scaled}));
    dispatch::KernelPlan p{};
    runtime::plan_info(h, &p);
    if (getenv("STAGES")) { // waits: not for comparing times
      runtime::Diagnostics g;
      OK(runtime::diagnostics(h, &g));
      fprintf(stderr, "%s s=%d scaled_k=%d:", p.scheme == dispatch::Scheme::Native ? "native" : "ours", p.basis_s, int(p.scaled_k));
      const char *names[] = {"scan", "sync", "bound", "encode", "modgemm", "crt", "native", "total"};
      for (int i = 0; i < int(runtime::Stage::Count); ++i) fprintf(stderr, " %s %.2f", names[i], g.ms[i]);
      fprintf(stderr, "\n");
    }
    ++plans[p.scheme == dispatch::Scheme::Native ? "native(reason " + std::to_string(int(p.fallback_reason)) + ")"
                                                 : "s=" + std::to_string(p.basis_s) + (p.outliers ? "+outliers" : "") + (p.scaled_k ? "/" + std::to_string(p.scaled_k) : "")];
  }
  string note() override {
    string s;
    for (auto &[k, c] : plans) s += (s.empty() ? "" : " ") + std::to_string(c) + "x" + k;
    return s;
  }
};
struct Gemmul8 : Gemm {
  bool int8, fast;
  int moduli;
  cublasHandle_t h = nullptr;
  cublasLtHandle_t lt = nullptr;
  void *work = nullptr;
  size_t have = 0;
  Gemmul8(bool int8, int moduli, bool fast) : int8(int8), fast(fast), moduli(moduli) {
    if (int8) OK(cublasCreate(&h)); else OK(cublasLtCreate(&lt));
  }
  ~Gemmul8() override {
    cudaDeviceSynchronize();
    if (h) cublasDestroy(h);
    if (lt) cublasLtDestroy(lt);
    cudaFree(work);
  }
  void run(bool tb, int64_t m, int64_t n, int64_t k, double al, const double *A, int64_t la, const double *B,
           int64_t lb, double be, double *C, int64_t lc) override {
    using gemmul8::Backend;
    const auto T = tb ? CUBLAS_OP_T : CUBLAS_OP_N;
    const auto go = [&](void *w) {
      return int8 ? gemmul8::gemm<Backend::INT8>(h, CUBLAS_OP_N, T, m, n, k, &al, A, la, B, lb, &be, C, lc, moduli, fast, w)
                  : gemmul8::gemmLt<Backend::FP8>(lt, CUBLAS_OP_N, T, m, n, k, &al, A, la, B, lb, &be, C, lc, moduli, fast, w);
    };
    const size_t need = size_t(go(nullptr)[0]);
    if (need > have) {
      OK(cudaDeviceSynchronize());
      cudaFree(work);
      OK(cudaMalloc(&work, have = need));
    }
    go(work);
    OK(cudaPeekAtLastError());
  }
};
struct Entry { string name; std::function<std::unique_ptr<Gemm>()> make; };
static vector<Entry> methods() {
  vector<Entry> e{{"native", [] { return std::make_unique<Cublas>(false); }},
                  {"residuum", [] { return std::make_unique<Ours>(); }},
                  {"cublas_emulated", [] { return std::make_unique<Cublas>(true); }}};
  e.push_back({"residuum_auto", [] { return std::make_unique<Ours>(); }});
  e.push_back({"residuum_one_scale", [] { return std::make_unique<Ours>(1, -1); }});
  for (int p : {4, 8, 16, 32})
    e.push_back({"residuum_scaled" + std::to_string(p), [=] { return std::make_unique<Ours>(1, -p); }});
  for (int p : {4, 8, 16, 32})
    e.push_back({"residuum_panels" + std::to_string(p), [=] { return std::make_unique<Ours>(p); }});
  const auto g = [&](bool int8, int s, bool fast) {
    e.push_back({string("gemmul8_") + (int8 ? "int8_" : "fp8_") + std::to_string(s) + (fast ? "_fast" : "_acc"),
                 [=] { return std::make_unique<Gemmul8>(int8, s, fast); }});
  };
  for (bool fast : {true, false}) for (int s = 14; s <= 20; ++s) g(true, s, fast);
  for (bool fast : {true, false}) for (int s : {12, 13, 15}) g(false, s, fast);
  if (const char *only = getenv("METHODS")) // names, separated by commas
    std::erase_if(e, [&](const Entry &x) { return ("," + string(only) + ",").find("," + x.name + ",") == string::npos; });
  return e;
}
// ---- native parts
static cublasHandle_t native;
static cusolverDnHandle_t solver;
static const double kOne = 1;
static int potrf(int n, double *A, int lda) {
  int lw, *info, r;
  OK(cusolverDnDpotrf_bufferSize(solver, CUBLAS_FILL_MODE_LOWER, n, A, lda, &lw));
  Dev w(size_t(lw) + 1);
  OK(cudaMalloc(&info, 4));
  OK(cusolverDnDpotrf(solver, CUBLAS_FILL_MODE_LOWER, n, A, lda, w.p, lw, info));
  OK(cudaMemcpy(&r, info, 4, cudaMemcpyDeviceToHost));
  cudaFree(info);
  return r;
}
static int getrf(int m, int n, double *A, int lda, int *piv) {
  int lw, *info, r;
  OK(cusolverDnDgetrf_bufferSize(solver, m, n, A, lda, &lw));
  Dev w(size_t(lw) + 1);
  OK(cudaMalloc(&info, 4));
  OK(cusolverDnDgetrf(solver, m, n, A, lda, w.p, piv, info));
  OK(cudaMemcpy(&r, info, 4, cudaMemcpyDeviceToHost));
  cudaFree(info);
  return r;
}
static void trsm(bool left, bool trans, bool unit, bool upper, int m, int n, const double *T, int ldt, double *B, int ldb) {
  OK(cublasDtrsm(native, left ? CUBLAS_SIDE_LEFT : CUBLAS_SIDE_RIGHT, upper ? CUBLAS_FILL_MODE_UPPER : CUBLAS_FILL_MODE_LOWER,
                 trans ? CUBLAS_OP_T : CUBLAS_OP_N, unit ? CUBLAS_DIAG_UNIT : CUBLAS_DIAG_NON_UNIT, m, n, &kOne, T, ldt, B, ldb));
}
struct Factor {
  int n, nb, *piv = nullptr; // piv relative to the start of its block column
  bool spd;
  Dev F;
  Factor(int n, int nb, bool spd) : n(n), nb(nb), spd(spd), F(size_t(n) * n) { OK(cudaMalloc(&piv, 4 * n)); }
  ~Factor() { cudaFree(piv); }
  double *at(int i, int j) { return F.p + i + size_t(j) * n; }
  void rows(int j, int b, int first, int cols) {
    if (cols > 0) swap_rows<<<(cols + 255) / 256, 256>>>(cols, b, piv + j, at(j, first), n);
  }
  int run(const Dev &A, Gemm &g) { // 0, or the column that failed
    F.copy(A);
    for (int j = 0; j < n; j += nb) {
      const int b = std::min(nb, n - j), rest = n - j - b;
      if (int bad = spd ? potrf(b, at(j, j), n) : getrf(n - j, b, at(j, j), n, piv + j)) return j + bad;
      if (!spd) rows(j, b, 0, j), rows(j, b, j + b, rest);
      if (!rest) break;
      if (spd) {
        trsm(false, true, false, false, rest, b, at(j, j), n, at(j + b, j), n);
        g.run(true, rest, rest, b, -1, at(j + b, j), n, at(j + b, j), n, 1, at(j + b, j + b), n);
      } else {
        trsm(true, false, true, false, b, rest, at(j, j), n, at(j, j + b), n);
        g.run(false, rest, rest, b, -1, at(j + b, j), n, at(j, j + b), n, 1, at(j + b, j + b), n);
      }
    }
    return 0;
  }
  void solve(double *x) {
    if (!spd) for (int j = 0; j < n; j += nb) swap_rows<<<1, 1>>>(1, std::min(nb, n - j), piv + j, x + j, n);
    trsm(true, false, !spd, false, n, 1, F.p, n, x, n);
    trsm(true, spd, false, !spd, n, 1, F.p, n, x, n);
  }
};
static double backward(int n, const Dev &A, const Dev &b, const Dev &xh, const Dev &xl, Dev &r) {
  Dev s(n);
  residual<<<(n + 255) / 256, 256>>>(n, A.p, b.p, xh.p, xl.p, r.p, s.p);
  const auto R = r.get(), S = s.get();
  double e = 0;
  for (int i = 0; i < n; ++i) e = std::isfinite(R[i]) ? std::max(e, fabs(R[i]) / S[i]) : INFINITY;
  return e;
}
static void solve_all(int n, int nb, bool spd, const vector<double> &hA, const vector<double> &hb) {
  Dev A(hA), b(hb), r(n), zero(vector<double>(n, 0.0));
  Factor f(n, nb, spd);
  vector<DD> ref(n, DD{0, 0});
  { // refinement with a double-double residual on the native factorization
    Cublas g(false);
    if (int bad = f.run(A, g)) { printf("the native factorization failed at column %d\n", bad); return; }
    Dev xh(vector<double>(n, 0.0)), xl(vector<double>(n, 0.0));
    double step = 0;
    int it = 0;
    for (; it < 60; ++it) {
      backward(n, A, b, xh, xl, r);
      f.solve(r.p);
      const auto d = r.get();
      vector<double> H(n), L(n);
      step = 0;
      double big = 0;
      for (int i = 0; i < n; ++i) {
        ref[i] = add(ref[i], {d[i], 0}), H[i] = ref[i].h, L[i] = ref[i].l;
        big = std::max(big, fabs(H[i])), step = std::max(step, fabs(d[i]));
      }
      xh.put(H), xl.put(L), step /= big;
      if (step < 1e-20) break;
    }
    printf("# reference: %d refinements, last relative correction %.1e\n", it + 1, step);
  }
  printf("method,failed_column,backward_rowwise,forward_max,forward_componentwise,plans\n");
  for (auto &e : methods()) {
    auto g = e.make();
    const int bad = f.run(A, *g);
    double back = NAN, fm = 0, fc = 0, big = 0;
    if (!bad) {
      Dev x(hb);
      f.solve(x.p);
      back = backward(n, A, b, x, zero, r);
      const auto X = x.get();
      for (int i = 0; i < n; ++i) {
        const double d = fabs((X[i] - ref[i].h) - ref[i].l);
        fm = std::max(fm, d), big = std::max(big, fabs(ref[i].h)), fc = std::max(fc, d / fabs(ref[i].h));
      }
    }
    printf("%s,%d,%.2e,%.2e,%.2e,%s\n", e.name.c_str(), bad, back, bad ? NAN : fm / big, bad ? NAN : fc, g->note().c_str());
    fflush(stdout);
  }
}
static vector<std::array<double, 2>> points(int n) {
  std::mt19937_64 rng(1);
  std::uniform_real_distribution<double> u(0, 1);
  vector<std::array<double, 2>> p(n);
  for (auto &x : p) x = {u(rng), u(rng)};
  return p;
}
static void chol(int n, int nb, double grade) {
  const auto p = points(n);
  vector<double> A(size_t(n) * n), b(n), d(n);
  for (int i = 0; i < n; ++i) d[i] = pow(10, -grade * i / (n - 1)), b[i] = d[i] * sin(6 * p[i][0]) * cos(5 * p[i][1]);
  for (int j = 0; j < n; ++j) for (int i = 0; i < n; ++i) {
    const double x = p[i][0] - p[j][0], y = p[i][1] - p[j][1];
    A[i + size_t(j) * n] = d[i] * d[j] * (exp(-(x * x + y * y) / (2 * 0.1 * 0.1)) + (i == j ? 1e-8 : 0));
  }
  printf("# chol n=%d nb=%d D=1..1e-%g, Gaussian kernel, length 0.1, nugget 1e-8\n", n, nb, grade);
  solve_all(n, nb, true, A, b);
}
static void lu(int n, int nb, double weight) { // Laplace u = f inside, w u = w g on the boundary
  auto p = points(n);
  const int edge = 4 * int(sqrt(double(n)));
  std::mt19937_64 rng(2);
  vector<int> order(n);
  for (int i = 0; i < n; ++i) order[i] = i;
  std::shuffle(order.begin(), order.end(), rng);
  vector<char> on(n, 0);
  for (int e = 0; e < edge; ++e) {
    auto &x = p[order[e]];
    on[order[e]] = 1;
    x[e % 2] = e / 2 % 2;
  }
  const double c = 1 / sqrt(double(n)), w = pow(10, weight);
  vector<double> A(size_t(n) * n), b(n);
  for (int j = 0; j < n; ++j) for (int i = 0; i < n; ++i) {
    const double x = p[i][0] - p[j][0], y = p[i][1] - p[j][1], q = x * x + y * y + c * c;
    A[i + size_t(j) * n] = on[i] ? w * sqrt(q) : (q + c * c) / (q * sqrt(q));
  }
  for (int i = 0; i < n; ++i) {
    const double u = sin(3 * p[i][0]) * cos(4 * p[i][1]);
    b[i] = on[i] ? w * u : -25 * u;
  }
  printf("# lu n=%d nb=%d, %d boundary rows with weight %g\n", n, nb, edge, w);
  solve_all(n, nb, false, A, b);
}
// P^(2^squarings), P >= 0. The result of the program: the probability of being in `to` at the
// end after a start with the weights `from`. stochastic: rows are divided by their sums after
// every squaring, in the reference as well; the sums would drift by 2^squarings u otherwise. CURVE=file: its error after every squaring.
static void squares(int n, const vector<double> &P, int squarings, const vector<double> &from, const vector<char> &to,
                    const string &title, bool stochastic) {
  Dev sums(size_t(2) * n * ((n + kStrip - 1) / kStrip));
  const auto fix = [&](double *x, double *low = nullptr) { // what any user of such matrices does
    if (!stochastic) return;
    const unsigned rows = unsigned(n + 255) / 256, strips = unsigned(n + kStrip - 1) / kStrip;
    auto *part = reinterpret_cast<DD *>(sums.p);
    strip_sums<<<dim3(rows, strips), 256>>>(n, x, low, part);
    row_sums<<<rows, 256>>>(n, int(strips), part);
    divide_rows<<<dim3(rows, unsigned(n)), 256>>>(n, x, low, part);
  };
  vector<int> start;
  for (int i = 0; i < n; ++i) if (from[i] > 0) start.push_back(i);
  const auto cross = [&](const double *x) {
    vector<double> row(n);
    double s = 0;
    for (int i : start) {
      OK(cudaMemcpy2D(row.data(), 8, x + i, size_t(n) * 8, 8, n, cudaMemcpyDeviceToHost));
      double r = 0;
      for (int j = 0; j < n; ++j) if (to[j]) r += row[j];
      s += from[i] * r;
    }
    return s;
  };
  Dev h(P), l(vector<double>(P.size(), 0.0)), h2(P.size()), l2(P.size());
  vector<double> exact;
  fix(h.p, l.p);
  for (int q = 0; q < squarings; ++q) {
    dd_square<<<dim3((n + 127) / 128, n), 128>>>(n, h.p, l.p, h2.p, l2.p);
    std::swap(h.p, h2.p), std::swap(l.p, l2.p);
    fix(h.p, l.p);
    exact.push_back(cross(h.p));
  }
  const auto R = h.get();
  double small = INFINITY, big = 0;
  for (double x : R) if (x > 0) small = std::min(small, x), big = std::max(big, x);
  printf("# %s, 2^%d steps, elements %.1e to %.1e, P = %.15e\n", title.c_str(), squarings, small, big, exact.back());
  printf("method,p,p_error,worst_p_error,at_squaring,not_positive,wrong_by_1e-6,ms,plans\n");
  FILE *curve = getenv("CURVE") ? fopen(getenv("CURVE"), "w") : nullptr;
  if (curve) {
    fprintf(curve, "method,squaring,exact,p\n");
  }
  for (auto &e : methods()) {
    auto g = e.make();
    Dev x(P), y(P.size());
    // Once without the clock: allocations and kernel loading, native included.
    double worst = 0, last = 0;
    int where = 0;
    for (int q = 0; q < squarings; ++q) {
      g->run(false, n, n, n, 1, x.p, n, x.p, n, 0, y.p, n);
      std::swap(x.p, y.p);
      fix(x.p);
      OK(cudaDeviceSynchronize());
      last = cross(x.p);
      const double error = exact[q] > 0 ? fabs(last / exact[q] - 1) : last != 0;
      if (!(error <= worst)) worst = error, where = q + 1;
      if (curve) fprintf(curve, "%s,%d,%.17g,%.17g\n", e.name.c_str(), q + 1, exact[q], last);
    }
    const auto X = x.get();
    double times[3];
    for (double &t : times) {
      if (auto *o = dynamic_cast<Ours *>(g.get())) o->plans.clear();
      x.put(P);
      OK(cudaDeviceSynchronize());
      const auto begin = std::chrono::steady_clock::now();
      for (int q = 0; q < squarings; ++q) {
        g->run(false, n, n, n, 1, x.p, n, x.p, n, 0, y.p, n);
        std::swap(x.p, y.p);
        fix(x.p);
      }
      OK(cudaDeviceSynchronize());
      t = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
    }
    std::sort(times, times + 3);
    size_t lost = 0, wrong = 0;
    for (size_t i = 0; i < X.size(); ++i) if (R[i] > 0) lost += !(X[i] > 0), wrong += !(fabs(X[i] - R[i]) <= 1e-6 * R[i]);
    printf("%s,%.6e,%.2e,%.2e,%d,%.4f%%,%.4f%%,%.1f,%s\n", e.name.c_str(), last, last / exact.back() - 1, worst, where,
           100.0 * lost / X.size(), 100.0 * wrong / X.size(), times[1], g->note().c_str());
    fflush(stdout);
  }
  if (curve) fclose(curve);
}
static void markov(int n, double barrier, int squarings) {
  // Nearest-neighbour hops in V = barrier (x^2 - 1)^2, x in [-1.5, 1.5], Metropolis rates.
  const auto V = [&](int i) { const double x = -1.5 + 3.0 * i / (n - 1); return barrier * (x * x - 1) * (x * x - 1); };
  vector<double> P(size_t(n) * n, 0.0), from(n, 0.0);
  vector<char> to(n, 0);
  for (int i = 0; i < n; ++i) {
    double stay = 1;
    for (int j : {i - 1, i + 1}) if (j >= 0 && j < n) {
      const double r = 0.25 * std::min(1.0, exp(V(i) - V(j)));
      P[i + size_t(j) * n] = r, stay -= r;
    }
    P[i + size_t(i) * n] = stay, to[i] = i >= n / 2;
  }
  from[int(0.5 / 3 * (n - 1))] = 1; // the left minimum
  squares(n, P, squarings, from, to, "markov n=" + std::to_string(n) + " barrier=" + std::to_string(barrier) + " kT", getenv("NORMALIZE"));
}
// Master equation of a network written by network.py: P(t) = exp(Q t) by scaling and squaring.
// With L the fastest escape, t0 = 1/L and M = I + Q / L >= 0, P(t0) = e^-1 sum M^i / i!: only sums
// of non-negative numbers. t = t0 2^squarings.
static void network(const char *file, int squarings) {
  FILE *f = fopen(file, "r");
  int n, i, j;
  if (!f || fscanf(f, "%d", &n) != 1) { printf("cannot read %s\n", file); return; }
  vector<double> from(n), M(size_t(n) * n, 0.0), escape(n, 0.0);
  vector<char> to(n);
  for (int v = 0; v < n; ++v) { OK(fscanf(f, "%lf %d", &from[v], &i) != 2); to[v] = char(i); }
  double k, fastest = 0;
  while (fscanf(f, "%d %d %lf", &i, &j, &k) == 3) M[i + size_t(j) * n] = k, escape[i] += k;
  fclose(f);
  for (double x : escape) fastest = std::max(fastest, x);
  for (double &x : M) x /= fastest;
  for (int v = 0; v < n; ++v) M[v + size_t(v) * n] = (fastest - escape[v]) / fastest;
  vector<double> I(M.size(), 0.0);
  for (int v = 0; v < n; ++v) I[v + size_t(v) * n] = 1;
  Cublas native(false);
  Dev m(M), sum(I), next(I);
  constexpr int kTerms = 20; // 1/21! < 2^-53 of the sum
  for (int t = kTerms; t; --t) { // sum = I + M sum / t
    next.put(I);
    native.run(false, n, n, n, 1.0 / t, m.p, n, sum.p, n, 1, next.p, n);
    std::swap(sum.p, next.p);
  }
  auto P = sum.get();
  for (double &x : P) x *= exp(-1.0);
  char title[300];
  snprintf(title, sizeof title, "network %s n=%d, t = %.3e", file, n, ldexp(1 / fastest, squarings));
  squares(n, P, squarings, from, to, title, true);
}
int main(int c, char **v) {
  if (c < 4) return 2;
  OK(cublasCreate(&native));
  OK(cublasSetMathMode(native, CUBLAS_DEFAULT_MATH));
  OK(cusolverDnCreate(&solver));
  if (!strcmp(v[1], "network")) { network(v[2], atoi(v[3])); return 0; }
  if (c < 5) return 2;
  if (!strcmp(v[1], "chol")) chol(atoi(v[2]), atoi(v[3]), atof(v[4]));
  else if (!strcmp(v[1], "lu")) lu(atoi(v[2]), atoi(v[3]), atof(v[4]));
  else if (!strcmp(v[1], "markov")) markov(atoi(v[2]), atof(v[3]), atoi(v[4]));
  else return 2;
}
