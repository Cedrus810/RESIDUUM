// An ordinary BLAS program that knows nothing about residuum. test.sh runs it with and
// without the preload.
//   client OUT cpu|gpu     who must compute the finite products
// Everything is checked here against 113-bit sums; OUT gets all results for comparison.
// Prints the number of calls.
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>
#ifdef RESIDUUM_ILP64
using Int = int64_t;
#define FORTRAN dgemm_64_
#define CBLAS cblas_dgemm_64
#else
using Int = int;
#define FORTRAN dgemm_
#define CBLAS cblas_dgemm
#endif
extern "C" {
void FORTRAN(const char *, const char *, const Int *, const Int *, const Int *, const double *,
             const double *, const Int *, const double *, const Int *, const double *, double *,
             const Int *);
void CBLAS(int, int, int, Int, Int, Int, double, const double *, Int, const double *, Int, double,
           double *, Int);
long products_computed();
}
#define REQUIRE(x)                                                                                 \
  do {                                                                                             \
    if (!(x)) {                                                                                    \
      fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x);                                 \
      exit(1);                                                                                     \
    }                                                                                              \
  } while (0)
static std::atomic<long> calls{0};
enum Interface { RowCblas = 101, ColCblas = 102, ColFortran };
struct Mat { // rows x cols in the layout of the interface, padding NaN
  Int rows, cols, ld;
  bool row;
  std::vector<double> x;
  Mat(Int r, Int c, bool row, Int pad, std::mt19937_64 &g) : rows(r), cols(c), ld((row ? c : r) + pad), row(row) {
    x.assign(size_t(ld * (row ? r : c)), NAN);
    std::uniform_real_distribution<double> u(-1, 1);
    for (Int j = 0; j < c; ++j)
      for (Int i = 0; i < r; ++i)
        at(i, j) = u(g);
  }
  double &at(Int i, Int j) { return x[size_t(row ? i * ld + j : i + j * ld)]; }
  double at(Int i, Int j) const { return x[size_t(row ? i * ld + j : i + j * ld)]; }
};
static void multiply(Interface f, int ta, int tb, Int m, Int n, Int k, double alpha, const Mat &A,
                     const Mat &B, double beta, Mat &C) {
  ++calls;
  if (f == ColFortran) {
    const char *op[] = {"n", "T", "c"};
    FORTRAN(op[ta], op[tb], &m, &n, &k, &alpha, A.x.data(), &A.ld, B.x.data(), &B.ld, &beta,
            C.x.data(), &C.ld);
  } else
    CBLAS(f, 111 + ta, 111 + tb, m, n, k, alpha, A.x.data(), A.ld, B.x.data(), B.ld, beta,
          C.x.data(), C.ld);
}
static bool same(double a, double b) { return !memcmp(&a, &b, 8); }
static void check(int ta, int tb, Int m, Int n, Int k, double alpha, const Mat &A, const Mat &B,
                  double beta, const Mat &old, const Mat &C) {
  const double g = double(k + 3) * 0x1p-53 / (1 - double(k + 3) * 0x1p-53);
  for (Int j = 0; j < n; ++j)
    for (Int i = 0; i < m; ++i) {
      if ((i + j) % 5) { // a fifth of the elements is enough to see a wrong path
        REQUIRE(std::isfinite(C.at(i, j)));
        continue;
      }
      __float128 sum = beta == 0 ? 0 : __float128(beta) * old.at(i, j), abs = sum < 0 ? -sum : sum;
      for (Int h = 0; h < k; ++h) {
        const __float128 t = __float128(alpha) * (ta ? A.at(h, i) : A.at(i, h)) *
                             (tb ? B.at(j, h) : B.at(h, j));
        sum += t, abs += t < 0 ? -t : t;
      }
      const __float128 e = sum - C.at(i, j);
      REQUIRE((e < 0 ? -e : e) <= abs * g); // false for NaN
    }
  // Nothing outside the matrix was written.
  const Int used = C.row ? C.cols : C.rows, lines = C.row ? C.rows : C.cols;
  for (Int l = 0; l < lines; ++l)
    for (Int p = used; p < C.ld; ++p)
      REQUIRE(same(C.x[size_t(l * C.ld + p)], old.x[size_t(l * C.ld + p)]));
}
int main(int argc, char **argv) {
  REQUIRE(argc == 3);
  const long finite = strcmp(argv[2], "gpu") ? 1 : 0; // products the original must see per call
  std::vector<double> all;
  std::mt19937_64 g(1);
  const double scalars[][2] = {{1, 0}, {-.7, 0}, {1, 1}, {.3, -1.7}};
  const Int shapes[][3] = {{33, 20, 25}, {130, 129, 70}, {1, 65, 64}};
  for (Interface f : {RowCblas, ColCblas, ColFortran})
    for (const auto &s : shapes)
      for (int ta = 0; ta < 3; ++ta)
        for (int tb = 0; tb < 3; ++tb)
          for (const auto &[alpha, beta] : scalars) {
            const Int m = s[0], n = s[1], k = s[2], pad = (ta + tb) % 2 ? 3 : 0;
            const bool row = f == RowCblas;
            const Mat A(ta ? k : m, ta ? m : k, row, pad, g), B(tb ? n : k, tb ? k : n, row, pad, g);
            Mat C(m, n, row, pad, g);
            if (beta == 0) // must not be read
              for (double &x : C.x)
                x = NAN;
            const Mat old = C;
            const long before = products_computed();
            multiply(f, ta, tb, m, n, k, alpha, A, B, beta, C);
            REQUIRE(products_computed() - before == finite);
            check(ta, tb, m, n, k, alpha, A, B, beta, old, C);
            all.insert(all.end(), C.x.begin(), C.x.end());
          }
  // Always the original: NaN, Inf, alpha = 0, not provable, bad arguments, empty products.
  const auto always = [&](double alpha, double beta, auto &&spoil) {
    Mat A(40, 50, false, 1, g), B(50, 30, false, 0, g), C(40, 30, false, 2, g);
    Int m = 40, n = 30, k = 50;
    spoil(A, B, C, m, n, k);
    const long before = products_computed();
    multiply(ColCblas, 0, 0, m, n, k, alpha, A, B, beta, C);
    REQUIRE(products_computed() - before == 1);
    all.insert(all.end(), C.x.begin(), C.x.end());
  };
  always(1, 0, [](Mat &A, Mat &, Mat &, Int &, Int &, Int &) { A.at(3, 4) = NAN; });
  always(.5, 2, [](Mat &, Mat &B, Mat &, Int &, Int &, Int &) { B.at(3, 4) = INFINITY; });
  always(0, .5, [](Mat &, Mat &, Mat &, Int &, Int &, Int &) {});
  always(1, 1, [](Mat &A, Mat &B, Mat &, Int &, Int &, Int &) {
    // Huge elements that only meet zeros: too many per row to split off, too many rows to repair.
    for (Int h = 0; h < 10; ++h) {
      for (Int i = 0; i < 40; ++i)
        A.at(i, h) = 0x1p600;
      for (Int j = 0; j < 30; ++j)
        B.at(h, j) = 0;
    }
  });
  always(1, 1, [](Mat &A, Mat &, Mat &, Int &, Int &, Int &) { A.ld = 39; });
  always(1, 1, [](Mat &, Mat &, Mat &C, Int &, Int &, Int &) { C.ld = 39; });
  always(1, 1, [](Mat &, Mat &, Mat &, Int &m, Int &, Int &) { m = -1; });
  always(1, 1, [](Mat &, Mat &, Mat &, Int &, Int &n, Int &) { n = 0; });
  always(1, .5, [](Mat &, Mat &, Mat &, Int &, Int &, Int &k) { k = 0; });
  { // Inf in one column of B: the others are finite. With RESIDUUM_HOST_PIPELINE only the block
    // around it goes to the original, which is one product as well.
    const Int m = 40, n = 130, k = 50, bad = 70;
    const Mat A(m, k, false, 1, g), good(k, n, false, 0, g), old(m, n, false, 2, g);
    Mat B = good, C = old, D = old;
    B.at(3, bad) = INFINITY;
    const long before = products_computed();
    multiply(ColCblas, 0, 0, m, n, k, .5, A, B, 2, C);
    REQUIRE(products_computed() - before == 1);
    multiply(ColCblas, 0, 0, m, n, k, .5, A, good, 2, D);
    for (Int i = 0; i < m; ++i) {
      REQUIRE(!std::isfinite(C.at(i, bad)));
      C.at(i, bad) = D.at(i, bad);
    }
    check(0, 0, m, n, k, .5, A, good, 2, old, C);
  }
  std::vector<std::thread> pool;
  const long before = products_computed();
  for (int t = 0; t < 8; ++t)
    pool.emplace_back([t] {
      std::mt19937_64 r(100 + uint64_t(t));
      const Int m = 60 + t, n = 50, k = 40;
      const Mat A(m, k, false, 0, r), B(k, n, false, 2, r), C(m, n, false, 1, r);
      std::vector<double> first;
      for (int i = 0; i < 20; ++i) {
        Mat D = C;
        multiply(ColCblas, 0, 0, m, n, k, 1, A, B, 1, D);
        if (!i)
          check(0, 0, m, n, k, 1, A, B, 1, C, D), first = D.x;
        REQUIRE(!memcmp(first.data(), D.x.data(), first.size() * 8));
      }
    });
  for (auto &t : pool)
    t.join();
  REQUIRE(products_computed() - before == 160 * finite);
  FILE *f = fopen(argv[1], "wb");
  REQUIRE(f && fwrite(all.data(), 8, all.size(), f) == all.size() && !fclose(f));
  printf("%ld\n", calls.load());
}
