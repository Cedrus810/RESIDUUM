#pragma once
#include "dispatcher/features/stats.h"
#include <cuda_runtime.h>
namespace residuum::dispatch {
// Bytes of scratch for scan_product_stats; 0 if the shape is not supported.
int64_t product_scratch_bytes(int64_t m, int64_t n, int64_t k, int batch = 1);
// Adds one window to the ProductStats of op(A) (m x k) and op(B) (k x n) from their scanned norms.
// Finite inputs. used = bit mask of the windows already added with the same scratch,
// which keeps the best code of every pair; 0 starts afresh. scratch and out are device memory. Same trans convention as
// the DGEMM driver: ta != 0 means A is stored k x m, tb != 0 B is n x k.
// batch > 1: independent products with a common result, the worst over all members.
// op(A) is then (batch * m) x k and op(B) k x (batch * n), member after member.
int scan_product_stats(cudaStream_t s, int ta, int tb, int64_t m, int64_t n,
                       int64_t k, const double *A, int64_t lda, const double *B,
                       int64_t ldb, const VecNorm *norm_a, const VecNorm *norm_b,
                       int window, uint32_t used, void *scratch, ProductStats *out,
                       int batch = 1);
// Follows scan_product_stats with the same operands and scratch: one more INT8 product, of
// the patterns x != 0. Codes that are still 0 become kTrueZero where no term of the sum is
// nonzero.
int scan_product_support(cudaStream_t s, int ta, int tb, int64_t m, int64_t n, int64_t k,
                         const double *A, int64_t lda, const double *B, int64_t ldb,
                         const VecNorm *norm_a, const VecNorm *norm_b, void *scratch);
// The codes of all pairs in that scratch: code(i, j) = codes[i + j * stride].
struct ProductCodes {
  const uint8_t *codes;
  int64_t stride;
};
ProductCodes product_codes(int64_t m, int64_t n, int64_t k, const void *scratch);
// ErrorSample of finite op(A), op(B) from their scanned norms, same conventions. scratch and out
// are device memory, *out is zero on entry.
int64_t error_sample_bytes(int64_t m, int64_t n, int64_t k);
int scan_error_sample(cudaStream_t s, int ta, int tb, int64_t m, int64_t n, int64_t k,
                      const double *A, int64_t lda, const double *B, int64_t ldb,
                      const VecNorm *norm_a, const VecNorm *norm_b, void *scratch,
                      ErrorSample *out, const float *l2_a = nullptr, const float *l2_b = nullptr);
struct CsNorm;
int scan_error_sample_cs(cudaStream_t s, int ta, int tb, int64_t m, int64_t n, int64_t k,
                         const double *A, int64_t lda, const double *B, int64_t ldb,
                         const CsNorm *cs_a, const CsNorm *cs_b, void *scratch, ErrorSample *out);
} // namespace residuum::dispatch
