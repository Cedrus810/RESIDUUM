#pragma once
#include <cstdint>
namespace residuum::oracle {
void exact_gemm(int64_t m, int64_t n, int64_t k, const double *a, int64_t lda,
                const double *b, int64_t ldb, uint64_t *c, int64_t ldc);
void mpfr_gemm(int64_t m, int64_t n, int64_t k, const double *a, int64_t lda,
               const double *b, int64_t ldb, uint64_t *c, int64_t ldc);
} // namespace residuum::oracle
