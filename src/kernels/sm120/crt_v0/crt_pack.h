#pragma once
#include "arithmetic/rns/basis.h"
#include "arithmetic/crt/partial.h"
#include "arithmetic/rounding/epilogue.h"
#include <cstdint>
#include <cuda_runtime.h>

namespace residuum::sm120 {

// Reconstructs centered wide integers via CRT-E from s canonical uint8 residue
// planes R[(l * n + j) * m + i] and packs binary64 outputs via single RNE into
// column-major C[i + j * ldc]. The default epilogue (mode 0, D = T) uses zero
// FP64 arithmetic; modes 1/2 apply alpha/beta per arithmetic/rounding/epilogue.h
// (mode 2 reads the old C element before overwriting it).
// part: one term of a sum of products with scales of their own (ADR-0017).
int crt_pack(cudaStream_t s, const basis::Table &t, int64_t m, int64_t n,
             const uint8_t *R, const int32_t *a, const int32_t *b, double *C,
             int64_t ldc, const arith::Epilogue &epi = {},
             const arith::PartialSum *part = nullptr);

} // namespace residuum::sm120
