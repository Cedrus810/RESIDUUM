#pragma once
// 2M complex product (ADR-0015): two modular products per modulus instead of four. With
// g^2 = -1 (mod p), plane 2l holds x + g y and plane 2l + 1 holds x - g y of an operand
// x + i y modulo the l-th modulus.
#include "arithmetic/rounding/epilogue.h"
#include "arithmetic/rns/basis.h"
#include "arithmetic/rns/generated/gaussian_tables.h"
#include <cstdint>
#include <cuda_runtime.h>
namespace residuum::sm120::gaussian {
inline const basis::Table *find_table(int s) {
  return s >= 2 && s <= basis::kMaxGaussian ? basis::kGaussianTables[s - 2] : nullptr;
}
inline int64_t padded(int64_t k) { return (k + 15) / 16 * 16; } // length of an encoded vector
// Vectors of k complex elements, interleaved: vector v is column v of X (ld x count) or, if
// rows, row v of X (ld x k). Scale of vector v: exp[v * exp_step]; at most `bits` bits.
//   planes[(z * count + v) * padded(k) + h], z < 2 s, zero for h >= k
int encode(cudaStream_t, const basis::Table &, bool rows, bool conjugate, int64_t count, int64_t k,
           const double *X, int64_t ld, const int32_t *exp, int exp_step, int bits, int8_t *planes);
// R[(z * n + j) * m + i]: products of the planes. Writes the real 2m x n matrix C (rows 2i: real,
// 2i + 1: imaginary parts) through the real epilogue. Scale of element (i, j): a[2 i] + b[j].
int crt_pack(cudaStream_t, const basis::Table &, int64_t m, int64_t n, const uint8_t *R,
             const int32_t *a, const int32_t *b, double *C, int64_t ldc, const arith::Epilogue &);
} // namespace residuum::sm120::gaussian
