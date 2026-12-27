#ifndef RESIDUUM_BLAS_H
#define RESIDUUM_BLAS_H
#include <residuum/runtime.h>
#ifdef __cplusplus
extern "C" {
#endif

/* C = alpha op(A) op(B) + beta C, all matrices column-major in device memory.
 * T, the product rounded once, obeys the contract of the handle; then
 *   alpha = 1, beta = 0: T            beta = 0: fl(alpha T), C is not read
 *   otherwise:           fma(alpha, T, fl(beta C))
 *   alpha = 0 or k = 0:  fl(beta C), +0 if beta = 0; A and B are not accessed.
 * With a fixed plan and device scalars alpha = 0 is not special: A and B are read.
 * No element of C may belong to A or B; blocks of one matrix are fine. After any status but SUCCESS and EXECUTION_FAILED C is
 * unchanged. The call returns before the result is ready, as in cuBLAS. */
RESIDUUM_API residuum_status residuum_dgemm(residuum_handle h, residuum_op transa,
                                            residuum_op transb, int64_t m, int64_t n,
                                            int64_t k, const double *alpha, const double *A,
                                            int64_t lda, const double *B, int64_t ldb,
                                            const double *beta, double *C, int64_t ldc);
/* The same with op(A) and / or op(B) prepared: the prepared object replaces A, lda or
 * B, ldb, which are ignored. A NULL object means the plain operand. */
RESIDUUM_API residuum_status residuum_dgemm_prepared(
    residuum_handle h, residuum_op transa, residuum_op transb, int64_t m, int64_t n,
    int64_t k, const double *alpha, residuum_prepared prepared_a, const double *A,
    int64_t lda, residuum_prepared prepared_b, const double *B, int64_t ldb,
    const double *beta, double *C, int64_t ldc);

/* D = alpha op(A) op(B) + beta C for complex matrices; C++ and CUDA complex types have the
 * same layout. RESIDUUM_OP_C conjugates and transposes. The contract holds for the real and
 * for the imaginary part of the product T, with |A||B| replaced by
 *     real: |Re A||Re B| + |Im A||Im B|      imaginary: |Re A||Im B| + |Im A||Re B|.
 * Each part is rounded once. alpha and beta real: as in residuum_dgemm, part by part.
 * Otherwise p + q (p if beta = 0) with p = alpha T and q = beta C computed as
 *     re = fma(ar, Tr, -(ai Ti))      im = fma(ar, Ti, ai Tr).
 * No fixed plan and no graph capture. residuum_get_plan_info describes the real 2m x n x 2k
 * product by which this is computed. */
typedef struct {
  double re, im;
} residuum_complex;
RESIDUUM_API residuum_status residuum_zgemm(residuum_handle h, residuum_op transa,
                                            residuum_op transb, int64_t m, int64_t n, int64_t k,
                                            const residuum_complex *alpha,
                                            const residuum_complex *A, int64_t lda,
                                            const residuum_complex *B, int64_t ldb,
                                            const residuum_complex *beta, residuum_complex *C,
                                            int64_t ldc);

/* `batch` independent products of one shape. All members are computed with one plan, but
 * every member has its own scales; the contract holds for each of them. If it cannot be
 * proved for one member, or one contains Inf or NaN, the whole batch is computed
 * natively. Fixed plans and graph capture are not supported.
 * Member b of A is A + b * stride_a; members of A and of B may coincide, members of C
 * must not overlap. */
RESIDUUM_API residuum_status residuum_dgemm_strided_batched(
    residuum_handle h, residuum_op transa, residuum_op transb, int64_t m, int64_t n,
    int64_t k, const double *alpha, const double *A, int64_t lda, int64_t stride_a,
    const double *B, int64_t ldb, int64_t stride_b, const double *beta, double *C,
    int64_t ldc, int64_t stride_c, int64_t batch);
/* The members are given by arrays of device pointers, themselves in device memory. */
RESIDUUM_API residuum_status residuum_dgemm_batched(
    residuum_handle h, residuum_op transa, residuum_op transb, int64_t m, int64_t n,
    int64_t k, const double *alpha, const double *const *A, int64_t lda,
    const double *const *B, int64_t ldb, const double *beta, double *const *C, int64_t ldc,
    int64_t batch);

#ifdef __cplusplus
}
#endif
#endif
