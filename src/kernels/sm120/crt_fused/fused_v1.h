#pragma once
#include "arithmetic/rns/basis.h"
#include "arithmetic/rounding/epilogue.h"
#include <cstdint>
#include <cuda_runtime.h>

namespace residuum::sm120 {

struct FusedConfig {
  int tile_m; // 64
  int tile_n; // 32
  int tile_k; // 64
  int stages; // 3
  int chunk[basis::kMaxModuli];
};

// V1 fused CRT-E + RNE pack kernel (64x32x64, register-resident WideUint<N>,
// zero global residue planes, zero FP64 arithmetic).
// Ap_rowmajor: s planes of RowMajor (M x K) centered int8 residues
// Bp_colmajor: s planes of ColMajor (K x N) centered int8 residues
// a: length M int32 row exponents, b: length N int32 col exponents
// C: ColMajor M x N binary64 output (ldc >= M)
// epi: alpha/beta epilogue (default mode 0: D = T, zero FP64 arithmetic).
int fused_v1(cudaStream_t s, const FusedConfig &cfg, const basis::Table &t,
             int64_t m, int64_t n, int64_t k, const int8_t *Ap_rowmajor,
             const int8_t *Bp_colmajor, const int32_t *a, const int32_t *b,
             double *C, int64_t ldc, const arith::Epilogue &epi = {});

} // namespace residuum::sm120
