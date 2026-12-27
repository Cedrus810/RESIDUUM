// ZGEMM (B-book Task 27, ADR-0014). The reference sums the four real products of every
// element exactly and knows nothing about the expansion into one real product.
//   test_zgemm [--memcheck]     fewer shapes
#include "../common/exact_acc.h"
#include "blas/complex/epilogue.h"
#include "dispatcher/features/scan_stats.h"
#include "gpu/dgemm_test_util.h"
#include "runtime/runtime.h"
#include <cublas_v2.h>
#include <residuum/blas.h>
using namespace residuum;
using blas::Complex;
using namespace residuum::dispatch;
using test::ExactAcc;
using Z = std::vector<Complex>;
struct ZMat { // stored, with NaN padding
  int64_t rows, cols, ld;
  Z x;
  ZMat(int64_t r, int64_t c, int64_t pad) : rows(r), cols(c), ld(r + pad), x(size_t(ld * std::max<int64_t>(c, 1)), {NAN, NAN}) {}
  Complex &at(int64_t i, int64_t j) { return x[size_t(i + j * ld)]; }
  const Complex &at(int64_t i, int64_t j) const { return x[size_t(i + j * ld)]; }
  Complex op(char t, int64_t i, int64_t j) const {
    const Complex z = t == 'N' ? at(i, j) : at(j, i);
    return {z.re, t == 'C' ? -z.im : z.im};
  }
};
static void fill(ZMat &a, double phi, std::mt19937_64 &g) {
  std::uniform_real_distribution<double> u(-1, 1);
  std::normal_distribution<double> n;
  for (int64_t j = 0; j < a.cols; ++j)
    for (int64_t i = 0; i < a.rows; ++i)
      a.at(i, j) = {u(g) * std::exp(phi * n(g)), u(g) * std::exp(phi * n(g))};
}
struct Dev {
  double *p;
  size_t n;
  explicit Dev(const Z &h) : n(h.size() * sizeof(Complex)) {
    CUDA_OK(cudaMalloc(&p, n));
    CUDA_OK(cudaMemcpy(p, h.data(), n, cudaMemcpyHostToDevice));
  }
  Z read() const {
    Z h(n / sizeof(Complex));
    CUDA_OK(cudaDeviceSynchronize());
    CUDA_OK(cudaMemcpy(h.data(), p, n, cudaMemcpyDeviceToHost));
    return h;
  }
  ~Dev() { cudaFree(p); }
};
static bool same(const Z &a, const Z &b) {
  return a.size() == b.size() && !memcmp(a.data(), b.data(), a.size() * sizeof(Complex));
}
struct Problem {
  char ta, tb;
  int64_t m, n, k;
  ZMat A, B, C;
  Problem(char ta, char tb, int64_t m, int64_t n, int64_t k, double phi, int pad, uint64_t seed)
      : ta(ta), tb(tb), m(m), n(n), k(k), A(ta == 'N' ? m : k, ta == 'N' ? k : m, pad),
        B(tb == 'N' ? k : n, tb == 'N' ? n : k, 2 * pad), C(m, n, pad) {
    std::mt19937_64 g(seed);
    fill(A, phi, g), fill(B, phi, g), fill(C, 0, g);
  }
  runtime::ComplexArgs args(Complex alpha, Complex beta, const Dev &a, const Dev &b, const Dev &c) const {
    return {ta, tb, m, n, k, {alpha.re, alpha.im}, a.p, A.ld, b.p, B.ld, {beta.re, beta.im}, c.p, C.ld};
  }
};
static const double kU = 0x1p-53;
// Largest error / (u S + ulp / 2) over the real and imaginary parts of every step-th element.
static double worst(const Problem &p, const Z &D, int step = 1) {
  double w = 0;
  ExactAcc pos[2], neg[2];
  for (int64_t j = 0; j < p.n; ++j)
    for (int64_t i = (j * 7) % step; i < p.m; i += step) {
      for (auto *x : {pos, neg})
        x[0].clear(), x[1].clear();
      const auto add = [&](int part, double x, double y, bool minus) {
        const bool negative = (std::signbit(x) != std::signbit(y)) != minus;
        (negative ? neg : pos)[part].add(x, y);
      };
      for (int64_t h = 0; h < p.k; ++h) {
        const Complex a = p.A.op(p.ta, i, h), b = p.B.op(p.tb, h, j);
        add(0, a.re, b.re, false), add(0, a.im, b.im, true);
        add(1, a.re, b.im, false), add(1, a.im, b.re, false);
      }
      const Complex d = D[size_t(i + j * p.C.ld)];
      for (int part = 0; part < 2; ++part) {
        const double t = part ? d.im : d.re;
        REQUIRE(std::isfinite(t));
        const __float128 e = ExactAcc::error(pos[part], neg[part], t);
        const double half = (std::nextafter(std::fabs(t), INFINITY) - std::fabs(t)) / 2;
        const __float128 bound = kU * (pos[part].value() + neg[part].value()) + half;
        w = std::max(w, double(e / bound));
      }
    }
  return w;
}
// T of the four-product method from the CPU reference: the real 2m x n x 2k product, the usual
// moduli, the bits (qa, qb) of the plan. The 2M method must give the same bits.
static void same_as_reference(const Problem &p, const Z &D, int qa, int qb) {
  const int64_t m = 2 * p.m, k = 2 * p.k;
  std::vector<double> A(size_t(m * k)), B(size_t(k * p.n));
  for (int64_t h = 0; h < p.k; ++h) {
    for (int64_t i = 0; i < p.m; ++i) {
      const Complex z = p.A.op(p.ta, i, h);
      A[size_t(2 * i + 2 * h * m)] = A[size_t(2 * i + 1 + (2 * h + 1) * m)] = z.re;
      A[size_t(2 * i + 1 + 2 * h * m)] = z.im, A[size_t(2 * i + (2 * h + 1) * m)] = -z.im;
    }
    for (int64_t j = 0; j < p.n; ++j) {
      const Complex z = p.B.op(p.tb, h, j);
      B[size_t(2 * h + j * k)] = z.re, B[size_t(2 * h + 1 + j * k)] = z.im;
    }
  }
  std::vector<uint64_t> T(size_t(m * p.n));
  REQUIRE(gemm_with_budget({qa, qb, true}, *find_basis(24), m, p.n, k, A.data(), m, B.data(), k, T.data(),
                           m) == RefStatus::Ok);
  for (int64_t j = 0; j < p.n; ++j)
    REQUIRE(!memcmp(&T[size_t(j * m)], &D[size_t(j * p.C.ld)], size_t(m) * 8));
}
static void padding_kept(const ZMat &C, const Z &D) {
  for (int64_t j = 0; j < C.cols; ++j)
    for (int64_t i = C.rows; i < C.ld; ++i)
      REQUIRE(!memcmp(&C.at(i, j), &D[size_t(i + j * C.ld)], sizeof(Complex)));
}
static blas::DgemmPath path(const runtime::Handle *h) { return runtime::last_call(h).path; }

// The scan reads the complex operands; the statistics are those of the vectors of the real
// form, field by field. Rows: the host sees the real and then the imaginary part of each row,
// in chunks as the kernel does.
static void scan_matches_host(const ZMat &X, bool rows, int copies) {
  const int64_t count = rows ? X.rows : X.cols, len = 2 * (rows ? X.cols : X.rows),
                wide = (X.cols + kRowChunk - 1) / kRowChunk * kRowChunk;
  std::vector<VecNorm> want;
  if (rows) {
    std::vector<uint64_t> flat(size_t(X.rows * 2 * wide));
    for (int64_t h = 0; h < X.cols; ++h)
      for (int64_t i = 0; i < X.rows; ++i) {
        flat[size_t(i + h * X.rows)] = std::bit_cast<uint64_t>(X.at(i, h).re);
        flat[size_t(i + (wide + h) * X.rows)] = std::bit_cast<uint64_t>(X.at(i, h).im);
      }
    side_stats_host(0, X.rows, 2 * wide, flat.data(), X.rows, &want);
  } else {
    side_stats_host(1, 2 * X.rows, X.cols, reinterpret_cast<const uint64_t *>(X.x.data()), 2 * X.ld, &want);
  }
  SideStats side = side_zero(), got;
  for (const VecNorm &v : want)
    side_add(side, v, len);
  const Dev D(X.x);
  VecNorm *norms;
  SideStats *out;
  CUDA_OK(cudaMalloc(&norms, size_t(copies * count + row_parts(2 * X.rows, X.cols)) * sizeof(VecNorm)));
  CUDA_OK(cudaMalloc(&out, sizeof *out));
  CUDA_OK(cudaMemset(out, 0, sizeof *out));
  const SideScan scan{!rows, 2 * X.rows, X.cols, D.p, 2 * X.ld, norms, out, rows, copies};
  REQUIRE(!scan_sides(nullptr, &scan, 1, norms + copies * count));
  std::vector<VecNorm> have(size_t(copies * count));
  CUDA_OK(cudaDeviceSynchronize());
  CUDA_OK(cudaMemcpy(have.data(), norms, have.size() * sizeof(VecNorm), cudaMemcpyDeviceToHost));
  CUDA_OK(cudaMemcpy(&got, out, sizeof got, cudaMemcpyDeviceToHost));
  for (size_t i = 0; i < have.size(); ++i)
    REQUIRE(!memcmp(&have[i], &want[i / size_t(copies)], sizeof(VecNorm)));
#define SAME(field)                                                                          \
  if (got.field != side.field)                                                               \
    fprintf(stderr, "%lldx%lld rows=%d copies=%d %s: %lld, host %lld\n", (long long)X.rows,    \
            (long long)X.cols, rows, copies, #field, (long long)got.field, (long long)side.field), exit(1)
  SAME(nonfinite); SAME(nonzero); SAME(need_bits); SAME(emax); SAME(inf_min); SAME(l1_min); SAME(ratio);
  SAME(l1_max.m); SAME(l1_max.e); // field by field: the struct has padding
#undef SAME
  CUDA_OK(cudaFree(norms));
  CUDA_OK(cudaFree(out));
}

int main(int argc, char **argv) {
  const bool few = argc > 1 && !strcmp(argv[1], "--memcheck");
  runtime::Handle *h;
  REQUIRE(!runtime::create(&h));
  cublasHandle_t q;
  REQUIRE(!cublasCreate(&q) && !cublasSetMathMode(q, CUBLAS_DEFAULT_MATH));
  const Complex one{1, 0}, zero{0, 0};
  // 0. The scan of complex operands.
  for (const auto &[r, c] : {std::pair{1, 1}, {31, 129}, {300, 64}, {70, 513}})
    for (double phi : {0., 5.}) {
      ZMat x(r, c, 3);
      std::mt19937_64 g(uint64_t(r + c));
      fill(x, phi, g);
      for (int64_t i = 0; r > 2 && i < c; ++i) // a row without imaginary part, a zero row
        x.at(1, i).im = 0, x.at(2, i) = zero;
      for (bool rows : {true, false})
        for (int copies : {1, 2})
          scan_matches_host(x, rows, copies);
    }
  printf("PASS scan of complex rows and columns, equal to the host statistics\n");
  const char ops[] = {'N', 'T', 'C'};
  bool four = false; // four real products instead of two
  const auto run = [&](const Problem &p, Complex alpha, Complex beta) {
    const Dev A(p.A.x), B(p.B.x), C(p.C.x);
    auto x = p.args(alpha, beta, A, B, C);
    x.four_products = four;
    REQUIRE(!runtime::zgemm(h, nullptr, {}, x, false));
    REQUIRE(!four || !runtime::last_call(h).kernel_plan.gaussian);
    return C.read();
  };
  // 1. The contract, all operations; C is not read when beta = 0.
  const int64_t shapes[][3] = {{1, 1, 1}, {33, 20, 25}, {64, 65, 130}, {129, 33, 64}, {5, 70, 1}};
  double w = 0;
  int calls = 0, products = 0, two = 0;
  for (const auto &s : shapes)
    for (char ta : ops)
      for (char tb : ops)
        for (double phi : {0., 2., 4.}) {
          if (few && (s[0] > 40 || phi == 2))
            continue;
          Problem p(ta, tb, s[0], s[1], s[2], phi, int(calls % 3), uint64_t(calls));
          for (int64_t j = 0; j < p.n; ++j)
            for (int64_t i = 0; i < p.m; ++i)
              p.C.at(i, j) = {NAN, NAN};
          for (bool x : {true, false}) {
            four = x;
            const Z D = run(p, one, zero);
            const auto plan = runtime::last_call(h).kernel_plan;
            REQUIRE(path(h) == DgemmPath::Emulated);
            padding_kept(p.C, D);
            w = std::max(w, worst(p, D, s[0] > 40 ? 5 : 1));
            ++products;
            // 2M reads the operands as they are unless a lower bound was needed.
            REQUIRE(!plan.gaussian || phi || !runtime::last_call(h).real_form_bytes);
            REQUIRE(plan.gaussian || runtime::last_call(h).real_form_bytes);
            if (plan.gaussian)
              same_as_reference(p, D, plan.qa, plan.qb), ++two;
          }
          ++calls;
        }
  printf("  %d products, %d of them 2M and bit-identical to the 4M reference; largest error %.3f of the bound\n",
         products, two, w);
  REQUIRE(w <= 1 && two * 3 > calls);
  printf("PASS contract: 9 operations, 3 dynamic ranges, exact reference\n");

  // 2. Scalars: the locked order of operations, applied to T on the host.
  const Complex scalars[][2] = {{{1, 0}, {1, 0}},      {{-.7, 0}, {0, 0}},   {{.3, 0}, {-1.7, 0}},
                                {{.3, -.4}, {0, 0}},   {{0, 1}, {1, 0}},     {{1, 0}, {.5, 2}},
                                {{.3, -.4}, {-1.7, .1}}, {{1e-3, 7}, {0, -1}}};
  for (char ta : ops) for (bool x : {true, false}) {
    four = x;
    const Problem p(ta, 'C', 40, 50, 60, 1, 2, 77);
    const Z T = run(p, one, zero);
    for (const auto &[alpha, beta] : scalars) {
      Z want = p.C.x;
      for (int64_t j = 0; j < p.n; ++j)
        for (int64_t i = 0; i < p.m; ++i) {
          Complex &c = want[size_t(i + j * p.C.ld)];
          const Complex t = T[size_t(i + j * p.C.ld)];
          if (alpha.im == 0 && beta.im == 0) {
            const Epilogue e = make_epilogue(alpha.re, beta.re);
            c = {std::bit_cast<double>(epilogue_apply_host(e, std::bit_cast<uint64_t>(t.re), std::bit_cast<uint64_t>(c.re))),
                 std::bit_cast<double>(epilogue_apply_host(e, std::bit_cast<uint64_t>(t.im), std::bit_cast<uint64_t>(c.im)))};
          } else {
            const Complex x = blas::complex_times(alpha, t);
            c = beta.re == 0 && beta.im == 0 ? x : blas::complex_plus(x, blas::complex_times(beta, c));
          }
        }
      REQUIRE(same(run(p, alpha, beta), want));
    }
  }
  printf("PASS alpha, beta: %zu pairs, bit-identical to the locked order\n", std::size(scalars));

  // 3. Nothing to multiply, native cases, refusals.
  {
    Problem p('N', 'N', 40, 30, 50, 0, 1, 5);
    for (Complex beta : {zero, one, Complex{.5, 0}, Complex{.5, -2}}) {
      Z want = p.C.x;
      for (int64_t j = 0; j < p.n; ++j)
        for (int64_t i = 0; i < p.m; ++i) {
          Complex &c = want[size_t(i + j * p.C.ld)];
          c = beta.im == 0 ? (beta.re == 0 ? zero : Complex{c.re * beta.re, c.im * beta.re})
                           : blas::complex_times(beta, c);
        }
      REQUIRE(same(run(p, zero, beta), want));
      Problem r = p;
      r.k = 0;
      REQUIRE(same(run(r, one, beta), want));
    }
    for (int bad = 0; bad < 3; ++bad) {
      Problem r = p;
      if (bad == 0)
        r.A.at(3, 4).im = NAN;
      if (bad == 1)
        r.B.at(3, 4).re = INFINITY;
      if (bad == 2) // huge elements that only meet zeros: too many to split off or to repair
        for (int64_t x = 0; x < 10; ++x) {
          for (int64_t i = 0; i < r.m; ++i)
            r.A.at(i, x) = {0x1p600, 0x1p600};
          for (int64_t j = 0; j < r.n; ++j)
            r.B.at(x, j) = zero;
        }
      const Complex alpha{.3, -.4}, beta{-1.7, .1};
      const Dev A(r.A.x), B(r.B.x), C(r.C.x), N(r.C.x);
      const auto rc = M1Status(runtime::zgemm(h, nullptr, {}, r.args(alpha, beta, A, B, C), false));
      REQUIRE(rc == (bad < 2 ? M1Status::NonFinite : M1Status::PlanRejected));
      REQUIRE(same(C.read(), r.C.x));
      REQUIRE(!runtime::zgemm(h, nullptr, {}, r.args(alpha, beta, A, B, C), true));
      REQUIRE(path(h) == DgemmPath::Native);
      const cuDoubleComplex a{alpha.re, alpha.im}, b{beta.re, beta.im};
      REQUIRE(!cublasZgemm(q, CUBLAS_OP_N, CUBLAS_OP_N, int(r.m), int(r.n), int(r.k), &a,
                           (cuDoubleComplex *)A.p, int(r.A.ld), (cuDoubleComplex *)B.p, int(r.B.ld),
                           &b, (cuDoubleComplex *)N.p, int(r.C.ld)));
      REQUIRE(same(C.read(), N.read()));
    }
    const Dev A(p.A.x), B(p.B.x), C(p.C.x);
    const auto position = [&](auto &&spoil) {
      auto x = p.args(one, one, A, B, C);
      spoil(x);
      REQUIRE(M1Status(runtime::zgemm(h, nullptr, {}, x)) == M1Status::InvalidValue);
      return runtime::last_call(h).bad_arg;
    };
    using X = runtime::ComplexArgs;
    REQUIRE(position([](X &x) { x.transa = 'X'; }) == 1 && position([](X &x) { x.transb = 0; }) == 2);
    REQUIRE(position([](X &x) { x.m = -1; }) == 3 && position([](X &x) { x.n = -1; }) == 4);
    REQUIRE(position([](X &x) { x.k = -1; }) == 5 && position([](X &x) { x.A = nullptr; }) == 7);
    REQUIRE(position([](X &x) { x.lda = 39; }) == 8 && position([](X &x) { x.B = nullptr; }) == 9);
    REQUIRE(position([](X &x) { x.ldb = 49; }) == 10 && position([](X &x) { x.C = nullptr; }) == 12);
    REQUIRE(position([](X &x) { x.ldc = 39; }) == 13);
    REQUIRE(same(C.read(), p.C.x));
  }
  printf("PASS beta alone, NaN / Inf / unprovable as native ZGEMM, refusals leave C, bad arguments\n");

  // 4. Less memory: the same bits, or refused. Never more than allowed.
  {
    const Problem p('C', 'T', 300, 200, 260, 2, 0, 9);
    four = true; // 2M and 4M may use different bits
    const Z full = run(p, {.3, -.4}, {1, 1});
    four = false;
    const size_t used = size_t(runtime::last_call(h).kernel_plan.workspace_bytes);
    int blocked = 0;
    for (double part : {.95, .8, .6, .3}) {
      Contract c;
      c.workspace_limit = size_t(double(used) * part);
      const Dev A(p.A.x), B(p.B.x), C(p.C.x);
      auto x = p.args({.3, -.4}, {1, 1}, A, B, C);
      x.four_products = true;
      const int rc = runtime::zgemm(h, nullptr, c, x, false);
      REQUIRE(same(C.read(), rc ? p.C.x : full));
      REQUIRE(rc || size_t(runtime::last_call(h).kernel_plan.workspace_bytes) <= c.workspace_limit);
      blocked += !rc;
    }
    REQUIRE(blocked > 0);
    printf("PASS workspace limit: %d of 4 limits in blocks, bit-identical\n", blocked);
  }
  // 5. Re = Ar Br - Ai Bi cancels, against four DGEMMs and a subtraction. Full binary64 data:
  // both keep |A||B|-relative accuracy, neither has correct digits left. Data of 40 bits are
  // quantized without error: then ours is the exact result rounded once.
  for (bool bits40 : {false, true}) {
    Problem p('N', 'N', 64, 64, 128, 0, 0, 11);
    const auto cut = [&](double v) { return bits40 ? std::ldexp(std::rint(std::ldexp(v, 40)), -40) : v; };
    for (int64_t x = 0; x < p.k; ++x) {
      for (int64_t i = 0; i < p.m; ++i)
        p.A.at(i, x).re = p.A.at(i, x).im = cut(p.A.at(i, x).re);
      for (int64_t j = 0; j < p.n; ++j) {
        Complex &b = p.B.at(x, j);
        b.re = cut(b.re), b.im = cut(b.re * (1 + 0x1p-30));
      }
    }
    const Z D = run(p, one, zero);
    const double ours = worst(p, D);
    Z separate = D;
    const auto part = [](const ZMat &z, bool im) {
      std::vector<double> r;
      for (const Complex &x : z.x)
        r.push_back(im ? x.im : x.re);
      return r;
    };
    const auto product = [&](bool ia, bool ib) {
      const auto a = part(p.A, ia), b = part(p.B, ib);
      std::vector<double> c(size_t(p.m * p.n));
      double *d;
      CUDA_OK(cudaMalloc(&d, (a.size() + b.size() + c.size()) * 8));
      CUDA_OK(cudaMemcpy(d, a.data(), a.size() * 8, cudaMemcpyHostToDevice));
      CUDA_OK(cudaMemcpy(d + a.size(), b.data(), b.size() * 8, cudaMemcpyHostToDevice));
      REQUIRE(!runtime::dgemm(h, nullptr, {}, 'N', 'N', p.m, p.n, p.k, 1, d, p.m, d + a.size(), p.k,
                              0, d + a.size() + b.size(), p.m));
      CUDA_OK(cudaDeviceSynchronize());
      CUDA_OK(cudaMemcpy(c.data(), d + a.size() + b.size(), c.size() * 8, cudaMemcpyDeviceToHost));
      cudaFree(d);
      return c;
    };
    const auto rr = product(0, 0), ii = product(1, 1), ri = product(0, 1), ir = product(1, 0);
    double ulp[2] = {};
    for (size_t e = 0; e < separate.size(); ++e) {
      separate[e] = {rr[e] - ii[e], ri[e] + ir[e]};
      __float128 exact = 0;
      const int64_t i = int64_t(e) % p.m, j = int64_t(e) / p.m;
      for (int64_t x = 0; x < p.k; ++x)
        exact += __float128(p.A.at(i, x).re) * p.B.at(x, j).re - __float128(p.A.at(i, x).im) * p.B.at(x, j).im;
      const double r = double(exact), u = std::nextafter(std::fabs(r), INFINITY) - std::fabs(r);
      int t = 0;
      for (double got : {D[e].re, separate[e].re}) {
        const __float128 d = exact - got;
        ulp[t] = std::max(ulp[t], double((d < 0 ? -d : d) / u)), ++t;
      }
    }
    printf("  cancelling real part, %s: ours %.3g ulp (%.3f of the bound), four DGEMMs %.3g ulp (%.3f)\n",
           bits40 ? "40-bit data" : "binary64 data", ulp[0], ours, ulp[1], worst(p, separate));
    REQUIRE(ours <= 1 && (!bits40 || (ulp[0] <= .5 && ulp[1] > 1)));
  }
  printf("PASS cancellation between Re Re and Im Im\n");
  // 6. The C interface: device scalars, another stream, stage times.
  {
    const Problem p('T', 'C', 90, 80, 70, 1, 1, 13);
    const Complex s[2] = {{.3, -.4}, {-1.7, .1}};
    const Z want = run(p, s[0], s[1]);
    residuum_handle c;
    cudaStream_t stream;
    REQUIRE(!residuum_create(&c, 0) && !cudaStreamCreate(&stream) && !residuum_set_stream(c, stream));
    const Dev A(p.A.x), B(p.B.x), scalars_at({s[0], s[1]});
    const auto z = [](double *x) { return reinterpret_cast<residuum_complex *>(x); };
    for (bool device : {false, true}) {
      const Dev C(p.C.x);
      REQUIRE(!residuum_set_pointer_mode(c, device ? RESIDUUM_POINTER_MODE_DEVICE : RESIDUUM_POINTER_MODE_HOST));
      const auto *alpha = device ? z(scalars_at.p) : reinterpret_cast<const residuum_complex *>(s);
      REQUIRE(!residuum_zgemm(c, RESIDUUM_OP_T, RESIDUUM_OP_C, p.m, p.n, p.k, alpha, z(A.p), p.A.ld,
                              z(B.p), p.B.ld, alpha + 1, z(C.p), p.C.ld));
      residuum_diagnostics d;
      d.struct_size = sizeof d;
      REQUIRE(!residuum_get_diagnostics(c, &d) && d.path == RESIDUUM_PATH_EMULATED && d.contract_proved);
      REQUIRE(d.total_ms > 0 && d.multiply_ms > 0 && d.encode_ms > 0);
      REQUIRE(same(C.read(), want));
    }
    REQUIRE(residuum_zgemm(c, RESIDUUM_OP_T, RESIDUUM_OP_C, -1, 1, 1, nullptr, nullptr, 1, nullptr, 1,
                           nullptr, nullptr, 1) == RESIDUUM_STATUS_INVALID_VALUE);
    REQUIRE(!residuum_destroy(c) && !cudaStreamDestroy(stream));
    printf("PASS C interface\n");
  }
  // 7. Larger, sampled.
  if (!few)
    for (double phi : {0., 3.}) for (bool x : {true, false}) {
      four = x;
      const Problem p('N', 'C', 1000, 700, 900, phi, 0, 15);
      const Z D = run(p, one, zero);
      REQUIRE(path(h) == DgemmPath::Emulated);
      const double r = worst(p, D, 499);
      printf("  1000 x 700 x 900, phi = %g: %s, s = %d, largest error %.3f of the bound (sampled)\n", phi,
             runtime::last_call(h).kernel_plan.gaussian ? "2M" : "4M", runtime::last_call(h).kernel_plan.basis_s, r);
      REQUIRE(r <= 1);
    }
  REQUIRE(!cublasDestroy(q) && !runtime::destroy(h));
  printf("ALL ZGEMM TESTS PASSED\n");
}
