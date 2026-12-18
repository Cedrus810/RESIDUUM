#pragma once
#include "arithmetic/rns/basis.h"
#include <cstdint>
#include <cuda_runtime.h>

namespace residuum::sm120 {

// Reconstructs centered wide integers via CRT-E from s canonical uint8 residue
// planes R[(l * n + j) * m + i] and packs binary64 outputs via single RNE into
// column-major C[i + j * ldc]. Zero FP64 arithmetic.
int crt_pack(cudaStream_t s, const basis::Table &t, int64_t m, int64_t n,
             const uint8_t *R, const int32_t *a, const int32_t *b, double *C,
             int64_t ldc);

} // namespace residuum::sm120
