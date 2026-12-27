#pragma once
// ZGEMM as one real product (ADR-0014). Complex matrices are stored interleaved, column by
// column; a complex M x N matrix is therefore also a real 2M x N one, row 2i holding the real
// and row 2i + 1 the imaginary parts of row i. With
//     A'(2i, 2h) = Re   A'(2i, 2h+1) = -Im   A'(2i+1, 2h) = Im   A'(2i+1, 2h+1) = Re
// of op(A)(i, h), and B'(2h, j), B'(2h+1, j) = Re, Im of op(B)(h, j),
//     op(A) op(B), seen as real 2M x N, = A' B'     (inner dimension 2K).
#include <cstdint>
#include <cuda_runtime.h>
namespace residuum::blas {
struct RealView { // a real operand op(X) of the expanded product
  char trans;
  const double *x;
  int64_t ld;
};
inline int64_t expanded_a_elements(int64_t m, int64_t k) { return 4 * m * k; }
// 0 if B can be used where it is.
inline int64_t expanded_b_elements(char tb, int64_t n, int64_t k) {
  return tb == 'N' ? 0 : 2 * n * k;
}
// t in {'N', 'T', 'C'}, shapes positive, ld in complex elements. out has room for the
// elements above. 0 = enqueued.
int expand_a(cudaStream_t, char ta, int64_t m, int64_t k, const double *A, int64_t lda, double *out,
             RealView *view);
int expand_b(cudaStream_t, char tb, int64_t n, int64_t k, const double *B, int64_t ldb, double *out,
             RealView *view);
// C = beta C, beta not 0.
int complex_scale(cudaStream_t, int64_t m, int64_t n, const double (&beta)[2], double *C, int64_t ldc);
// D = alpha T + beta C for complex m x n matrices; T has leading dimension m. The order of the
// operations is that of complex_epilogue.
int complex_axpby(cudaStream_t, int64_t m, int64_t n, const double (&alpha)[2], const double *T,
                  const double (&beta)[2], double *C, int64_t ldc);
} // namespace residuum::blas
