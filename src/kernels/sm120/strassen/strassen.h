#pragma once
// One level of Strassen-Winograd over the residue rings. Exact: the 7 products
// give the same canonical residues as the plain modular GEMM, so C is bitwise
// equal. The operand sums are formed while encoding and the product sums inside
// CRT-E; no extra pass touches global memory.
//
// Halves hm, hn, hk: blas::strassen_halves; elements past the operands are zero.
//   P (7 s hv hk bytes): product o, plane l, vector v: ((o s + l) hv + v) hk + h
//   Q (7 s hm hn bytes): product o, plane l, column j: ((o s + l) hn + j) hm + i
#include "arithmetic/rns/basis.h"
#include "arithmetic/rounding/epilogue.h"
#include <cstdint>
#include <cuda_runtime.h>
namespace residuum::sm120::strassen {
// Vectors are rows of op(A) or columns of op(B) (side_b), exp their exponents.
// transposed: X[v + h * ld] instead of X[h + v * ld]. X must be finite.
int encode(cudaStream_t s, const basis::Table &t, bool side_b, bool transposed,
           int64_t vectors, int64_t k, int64_t hv, int64_t hk, const double *X,
           int64_t ld, const int32_t *exp, int8_t *P);
// chunk: safe K chunks per modulus, as for modgemm_tn_batched.
int products(cudaStream_t s, const basis::Table &t, const int *chunk, int64_t hm,
             int64_t hn, int64_t hk, const int8_t *A, const int8_t *B, uint8_t *Q);
// The same with less memory, moduli l0 ... l0 + part.s - 1 of a basis at a time: encode() and
// products() with `part`, then fold() keeps what the CRT needs of these 7 products:
//   F (4 s hm hn bytes): quadrant q, plane l, column j: ((q s + l) hn + j) hm + i
basis::Table part_of(const basis::Table &t, int l0, int count);
int fold(cudaStream_t s, const basis::Table &t, int l0, int count, int64_t hm, int64_t hn,
         const uint8_t *Q, uint8_t *F);
// As crt_pack, from the 7 products, or from F if folded.
int crt(cudaStream_t s, const basis::Table &t, int64_t m, int64_t n, int64_t hm,
        int64_t hn, const uint8_t *Q, const int32_t *a, const int32_t *b,
        double *C, int64_t ldc, const arith::Epilogue &epi = {}, bool folded = false);
} // namespace residuum::sm120::strassen
