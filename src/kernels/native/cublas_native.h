#pragma once
// Path C (B-book Task 19): native FP64 DGEMM through a private cuBLAS handle
// with fixed-point emulation off. The caller's handles are never touched.
// One NativeBlas must not be used from two threads at once (as in cuBLAS).
#include <cstdint>
#include <cuda_runtime.h>
namespace residuum {
struct NativeBlas;
int native_create(NativeBlas **h, int device);
// Host scalars, device pointers, 64-bit shapes; enqueued on stream s.
int native_dgemm(NativeBlas *h, cudaStream_t s, bool trans_a, bool trans_b,
                 int64_t m, int64_t n, int64_t k, double alpha, const double *A,
                 int64_t lda, const double *B, int64_t ldb, double beta,
                 double *C, int64_t ldc);
// alpha and beta in device memory.
int native_dgemm_at(NativeBlas *h, cudaStream_t s, bool trans_a, bool trans_b,
                    int64_t m, int64_t n, int64_t k, const double *alpha,
                    const double *A, int64_t lda, const double *B, int64_t ldb,
                    const double *beta, double *C, int64_t ldc);
// Batches of one shape: base + b * stride, or device arrays of device pointers.
int native_dgemm_strided(NativeBlas *h, cudaStream_t s, bool trans_a, bool trans_b,
                         int64_t m, int64_t n, int64_t k, double alpha, const double *A,
                         int64_t lda, int64_t stride_a, const double *B, int64_t ldb,
                         int64_t stride_b, double beta, double *C, int64_t ldc,
                         int64_t stride_c, int64_t batch);
int native_dgemm_batched(NativeBlas *h, cudaStream_t s, bool trans_a, bool trans_b,
                         int64_t m, int64_t n, int64_t k, double alpha,
                         const double *const *A, int64_t lda, const double *const *B,
                         int64_t ldb, double beta, double *const *C, int64_t ldc,
                         int64_t batch);
// Complex, interleaved; op in {'N', 'T', 'C'}, scalars as {re, im}.
int native_zgemm(NativeBlas *h, cudaStream_t s, char trans_a, char trans_b, int64_t m, int64_t n,
                 int64_t k, const double (&alpha)[2], const double *A, int64_t lda, const double *B,
                 int64_t ldb, const double (&beta)[2], double *C, int64_t ldc);
int native_destroy(NativeBlas *h);
} // namespace residuum
