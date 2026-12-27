#include "cublas_native.h"
#include <cublas_v2.h>
#include <new>
namespace residuum {
struct NativeBlas {
  cublasHandle_t handle;
  int device;
};
int native_create(NativeBlas **out, int device) {
  int current = 0;
  if (!out || cudaGetDevice(&current) || cudaSetDevice(device))
    return 1;
  cublasHandle_t h = nullptr;
  bool ok = cublasCreate(&h) == CUBLAS_STATUS_SUCCESS;
  // Explicit, so that no library default can turn on FP64 emulation.
  ok = ok && cublasSetMathMode(h, CUBLAS_DEFAULT_MATH) == CUBLAS_STATUS_SUCCESS;
  cublasMath_t mode;
  ok = ok && cublasGetMathMode(h, &mode) == CUBLAS_STATUS_SUCCESS &&
       !(mode & CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH);
  ok = ok && cublasSetPointerMode(h, CUBLAS_POINTER_MODE_HOST) ==
                 CUBLAS_STATUS_SUCCESS;
  *out = ok ? new (std::nothrow) NativeBlas{h, device} : nullptr;
  if (!*out && h)
    cublasDestroy(h);
  cudaSetDevice(current);
  return *out ? 0 : 1;
}
static cublasOperation_t op(bool t) { return t ? CUBLAS_OP_T : CUBLAS_OP_N; }
static bool bind(NativeBlas *h, cublasPointerMode_t mode, cudaStream_t s) {
  int device = -1;
  return h && !cudaGetDevice(&device) && device == h->device &&
         cublasSetStream(h->handle, s) == CUBLAS_STATUS_SUCCESS &&
         cublasSetPointerMode(h->handle, mode) == CUBLAS_STATUS_SUCCESS;
}
static int run(NativeBlas *h, cublasPointerMode_t mode, cudaStream_t s, bool ta, bool tb,
               int64_t m, int64_t n, int64_t k, const double *alpha, const double *A,
               int64_t lda, const double *B, int64_t ldb, const double *beta, double *C,
               int64_t ldc) {
  if (!bind(h, mode, s))
    return 1;
  return cublasDgemm_64(h->handle, op(ta), op(tb), m, n, k, alpha, A, lda, B, ldb, beta, C,
                        ldc) == CUBLAS_STATUS_SUCCESS
             ? 0
             : 2;
}
int native_dgemm_strided(NativeBlas *h, cudaStream_t s, bool ta, bool tb, int64_t m,
                         int64_t n, int64_t k, double alpha, const double *A, int64_t lda,
                         int64_t stride_a, const double *B, int64_t ldb, int64_t stride_b,
                         double beta, double *C, int64_t ldc, int64_t stride_c,
                         int64_t batch) {
  if (!bind(h, CUBLAS_POINTER_MODE_HOST, s))
    return 1;
  return cublasDgemmStridedBatched_64(h->handle, op(ta), op(tb), m, n, k, &alpha, A, lda,
                                      stride_a, B, ldb, stride_b, &beta, C, ldc, stride_c,
                                      batch) == CUBLAS_STATUS_SUCCESS
             ? 0
             : 2;
}
int native_dgemm_batched(NativeBlas *h, cudaStream_t s, bool ta, bool tb, int64_t m,
                         int64_t n, int64_t k, double alpha, const double *const *A,
                         int64_t lda, const double *const *B, int64_t ldb, double beta,
                         double *const *C, int64_t ldc, int64_t batch) {
  if (!bind(h, CUBLAS_POINTER_MODE_HOST, s))
    return 1;
  return cublasDgemmBatched_64(h->handle, op(ta), op(tb), m, n, k, &alpha, A, lda, B, ldb,
                               &beta, C, ldc, batch) == CUBLAS_STATUS_SUCCESS
             ? 0
             : 2;
}
int native_dgemm(NativeBlas *h, cudaStream_t s, bool ta, bool tb, int64_t m, int64_t n,
                 int64_t k, double alpha, const double *A, int64_t lda, const double *B,
                 int64_t ldb, double beta, double *C, int64_t ldc) {
  return run(h, CUBLAS_POINTER_MODE_HOST, s, ta, tb, m, n, k, &alpha, A, lda, B, ldb, &beta, C,
             ldc);
}
int native_dgemm_at(NativeBlas *h, cudaStream_t s, bool ta, bool tb, int64_t m, int64_t n,
                    int64_t k, const double *alpha, const double *A, int64_t lda,
                    const double *B, int64_t ldb, const double *beta, double *C,
                    int64_t ldc) {
  return run(h, CUBLAS_POINTER_MODE_DEVICE, s, ta, tb, m, n, k, alpha, A, lda, B, ldb, beta, C,
             ldc);
}
int native_zgemm(NativeBlas *h, cudaStream_t s, char ta, char tb, int64_t m, int64_t n, int64_t k,
                 const double (&alpha)[2], const double *A, int64_t lda, const double *B, int64_t ldb,
                 const double (&beta)[2], double *C, int64_t ldc) {
  if (!bind(h, CUBLAS_POINTER_MODE_HOST, s))
    return 1;
  const auto operation = [](char t) {
    return t == 'N' ? CUBLAS_OP_N : t == 'T' ? CUBLAS_OP_T : CUBLAS_OP_C;
  };
  const cuDoubleComplex a{alpha[0], alpha[1]}, b{beta[0], beta[1]};
  const auto z = [](const double *x) { return reinterpret_cast<const cuDoubleComplex *>(x); };
  return cublasZgemm_64(h->handle, operation(ta), operation(tb), m, n, k, &a, z(A), lda, z(B), ldb,
                        &b, reinterpret_cast<cuDoubleComplex *>(C), ldc) == CUBLAS_STATUS_SUCCESS
             ? 0
             : 2;
}
int native_destroy(NativeBlas *h) {
  if (!h)
    return 0;
  int rc = cublasDestroy(h->handle) == CUBLAS_STATUS_SUCCESS ? 0 : 1;
  delete h;
  return rc;
}
} // namespace residuum
