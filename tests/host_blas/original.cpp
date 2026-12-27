// Stands in for the BLAS of the system: plain loops, both integer widths, and a counter, so
// that the test knows who computed a product. As in the reference CBLAS, cblas_dgemm calls
// dgemm_ through the dynamic linker, where a preloaded library sees it again.
#include <atomic>
#include <cstdint>
#include <utility>
static std::atomic<long> products{0};
template <class Int>
static void core(const char *ta, const char *tb, const Int *m, const Int *n, const Int *k,
                 const double *alpha, const double *A, const Int *lda, const double *B, const Int *ldb,
                 const double *beta, double *C, const Int *ldc) {
  ++products;
  const bool x = *ta != 'N' && *ta != 'n', y = *tb != 'N' && *tb != 'n';
  if (*m < 0 || *n < 0 || *k < 0 || *lda < (x ? *k : *m) || *ldb < (y ? *n : *k) || *ldc < *m)
    return; // xerbla
  for (Int j = 0; j < *n; ++j)
    for (Int i = 0; i < *m; ++i) {
      double s = 0;
      if (*alpha != 0)
        for (Int h = 0; h < *k; ++h)
          s += A[x ? h + i * *lda : i + h * *lda] * B[y ? j + h * *ldb : h + j * *ldb];
      double &c = C[i + j * *ldc];
      c = (*alpha != 0 ? *alpha * s : 0) + (*beta != 0 ? *beta * c : 0);
    }
}
#define BLAS(Int, fortran, cblas)                                                                  \
  void fortran(const char *ta, const char *tb, const Int *m, const Int *n, const Int *k,           \
               const double *alpha, const double *A, const Int *lda, const double *B,              \
               const Int *ldb, const double *beta, double *C, const Int *ldc) {                    \
    core(ta, tb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);                                    \
  }                                                                                                \
  void cblas(int order, int ta, int tb, Int m, Int n, Int k, double alpha, const double *A, Int lda, \
             const double *B, Int ldb, double beta, double *C, Int ldc) {                          \
    const char *x = ta == 111 ? "N" : "T", *y = tb == 111 ? "N" : "T";                             \
    if (order == 101)                                                                              \
      fortran(y, x, &n, &m, &k, &alpha, B, &ldb, A, &lda, &beta, C, &ldc);                         \
    else                                                                                           \
      fortran(x, y, &m, &n, &k, &alpha, A, &lda, B, &ldb, &beta, C, &ldc);                         \
  }
extern "C" {
BLAS(int, dgemm_, cblas_dgemm)
BLAS(int64_t, dgemm_64_, cblas_dgemm_64)
long products_computed() { return products; }
}
