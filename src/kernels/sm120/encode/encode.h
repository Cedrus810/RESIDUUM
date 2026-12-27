#pragma once
#include "arithmetic/rns/basis.h"
#include <cstdint>
#include <cuda_runtime.h>

namespace residuum::sm120 {

struct ScanResult {
  int32_t *exp;    // length M (which==0) or N (which==1), device memory
  uint8_t *exact;  // length M or N, device memory
  uint32_t *umax;  // global max |X|, 4 limbs (little-endian), device memory
  uint32_t *flags; // bit0: non-finite input observed, device memory
};

// which: 0 = row reduction (A, M x K), 1 = col reduction (B, K x N)
// Column-major X with leading dimension ld >= rows. No FP64 arithmetic.
// Returns 0 on success, non-zero on invalid arguments or CUDA launch error.
int scan_matrix(cudaStream_t s, int which, int64_t rows, int64_t cols,
                const double *X, int64_t ld, int q, ScanResult out);

// cut > 0 (outlier split, ADR-0012): elements with |x| >= 2^(exp + cut) are
// encoded as 0.
// bits: every other element is at most 2^(exp + bits) in magnitude (the bit budget q);
// fewer bits need less arithmetic.
// Encodes finite column-major X into s centered int8 residue planes:
//   which == 0 (A, M x K): planes[(l * K + h) * M + i] (column-major per plane)
//   which == 1 (B, K x N): planes[(l * N + j) * K + h] (column-major / K-major)
int encode_matrix(cudaStream_t s, int which, const basis::Table &t,
                  int64_t rows, int64_t cols, const double *X, int64_t ld,
                  const int32_t *exp, int8_t *planes, int cut = 0,
                  int bits = 127);

// Encodes finite column-major A (M x K, ld >= M) into s K-major (RowMajor)
// int8 residue planes: planes[(l * M + i) * K + h], ready for modgemm_tn & V1.
int encode_matrix_a_rowmajor(cudaStream_t s, const basis::Table &t, int64_t m,
                             int64_t k, const double *A, int64_t lda,
                             const int32_t *exp, int8_t *planes, int cut = 0,
                             int bits = 127);

} // namespace residuum::sm120
