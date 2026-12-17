#include "exact_gemm.h"
#include "common/check.h"
#include <cmath>
namespace residuum::oracle {
// Each finite binary64 is an integer multiple of 2^-1074.
static mpz_class units(double x) {
  mpq_class q = scaled(mpq_class(x), 1074);
  return q.get_num();
}
void exact_gemm(int64_t m, int64_t n, int64_t k, const double *a, int64_t lda,
                const double *b, int64_t ldb, uint64_t *c, int64_t ldc) {
  for (int64_t j = 0; j < n; ++j)
    for (int64_t i = 0; i < m; ++i) {
      mpz_class sum = 0;
      for (int64_t h = 0; h < k; ++h)
        sum += units(a[h * lda + i]) * units(b[j * ldb + h]);
      c[j * ldc + i] = rounded(sum, -2148);
    }
}
void mpfr_gemm(int64_t m, int64_t n, int64_t k, const double *a, int64_t lda,
               const double *b, int64_t ldb, uint64_t *c, int64_t ldc) {
  for (int64_t j = 0; j < n; ++j)
    for (int64_t i = 0; i < m; ++i) {
      int lo = 0, hi = 0;
      for (int64_t h = 0; h < k; ++h) {
        double x = a[h * lda + i], y = b[j * ldb + h];
        if (!x || !y)
          continue;
        int e = std::ilogb(x) + std::ilogb(y);
        lo = std::min(lo, e);
        hi = std::max(hi, e);
      }
      mpfr_t sum, x, y;
      mpfr_inits2(106 + hi - lo + std::bit_width(uint64_t(k - 1)), sum, x, y,
                  (mpfr_ptr) nullptr);
      mpfr_set_zero(sum, 1);
      for (int64_t h = 0; h < k; ++h) {
        mpfr_set_d(x, a[h * lda + i], MPFR_RNDN);
        mpfr_set_d(y, b[j * ldb + h], MPFR_RNDN);
        CHECK(!mpfr_fma(sum, x, y, sum, MPFR_RNDN));
      }
      c[j * ldc + i] = std::bit_cast<uint64_t>(mpfr_get_d(sum, MPFR_RNDN));
      mpfr_clears(sum, x, y, (mpfr_ptr) nullptr);
    }
}
} // namespace residuum::oracle
