#pragma once
// CRT-E + outlier products + one RNE (ADR-0012).
#include "arithmetic/rns/basis.h"
#include "arithmetic/crt/partial.h"
#include "arithmetic/rounding/epilogue.h"
#include <cstdint>
#include <cuda_runtime.h>
namespace residuum::sm120 {
// Up to t outliers per vector: index[v * t + i] = k or -1, value = binary64.
struct OutlierList {
  const int32_t *index;
  const uint64_t *value;
};
// One block of C. A_col[i + k * lda] is op(A), B_row[j + k * ldb] is op(B),
// both starting at the block's first row / column, as do the lists, a and b.
// R holds the canonical residues of the dense product as in crt_pack; part as there.
int outlier_pack(cudaStream_t s, const basis::Table &t, int64_t m, int64_t n,
                 const uint8_t *R, const int32_t *a, const int32_t *b, int qa,
                 int outliers, OutlierList list_a, OutlierList list_b,
                 const double *A_col, int64_t lda, const double *B_row,
                 int64_t ldb, double *C, int64_t ldc, const arith::Epilogue &epi,
                 const arith::PartialSum *part = nullptr);
// Y[c + r * cols] = X[r + c * ld]
int transpose(cudaStream_t s, int64_t rows, int64_t cols, const double *X,
              int64_t ld, double *Y);
} // namespace residuum::sm120
