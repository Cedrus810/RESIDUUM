#include "strassen.h"
#include "arithmetic/crt/crt_e.h"
#include "arithmetic/quantize/quantize.h"
#include "arithmetic/rounding/binary64.h"
#include "arithmetic/rns/moduli.h"
#include "arithmetic/rns/residue.h"
#include "kernels/sm120/int8_gemm/modgemm.h"
#include <type_traits>
#include <utility>
namespace residuum::sm120::strassen {
namespace {
using namespace residuum::arith;
struct Fixed { // quantized element
  uint32_t limb[4];
  bool neg;
};
// x in [-2R, 2R] back to a centered residue.
__device__ __forceinline__ int center(int x, int p) {
  if (x > p / 2)
    x -= p;
  if (x < -((p - 1) / 2))
    x += p;
  return x;
}
// q[hv][hk]: the residues of one element of each quadrant, hv = vector half,
// hk = inner-index half. out[o] = operand of product o.
__device__ __forceinline__ void operands(bool side_b, const int (&q)[2][2], int p,
                                         int (&out)[7]) {
  if (side_b) { // B is stored by column: q[1][0] = B12, q[0][1] = B21
    const int t1 = center(q[1][0] - q[0][0], p), t2 = center(q[1][1] - t1, p);
    out[0] = q[0][0], out[1] = q[0][1], out[2] = q[1][1];
    out[3] = center(t2 - q[0][1], p), out[4] = t1, out[5] = t2;
    out[6] = center(q[1][1] - q[1][0], p);
  } else {
    const int s1 = center(q[1][0] + q[1][1], p), s2 = center(s1 - q[0][0], p);
    out[0] = q[0][0], out[1] = q[0][1], out[2] = center(q[0][1] - s2, p);
    out[3] = q[1][1], out[4] = s1, out[5] = s2;
    out[6] = center(q[0][0] - q[1][0], p);
  }
}
struct Encode {
  Moduli mod;
  bool side_b;
  int64_t vectors, k, hv, hk, ld;
  const uint64_t *X;
  const int32_t *exp;
  int8_t *P;
};
constexpr int kDirect = 256;
// X stored with the inner index contiguous.
__global__ void __launch_bounds__(kDirect) encode_direct(Encode e) {
  const int64_t h = int64_t(blockIdx.x) * kDirect + threadIdx.x;
  if (h >= e.hk)
    return;
  for (int64_t v = blockIdx.y; v < e.hv; v += gridDim.y) {
    Fixed x[2][2];
#pragma unroll
    for (int a = 0; a < 2; ++a) {
      const int64_t vec = v + a * e.hv;
      const int32_t ex = vec < e.vectors ? e.exp[vec] : 0;
#pragma unroll
      for (int b = 0; b < 2; ++b) {
        const int64_t in = h + b * e.hk;
        const uint64_t bits = vec < e.vectors && in < e.k ? e.X[in + vec * e.ld] : 0;
        x[a][b].neg = quantize_wide(bits, ex, x[a][b].limb);
      }
    }
    for (int l = 0; l < e.mod.s; ++l) {
      const int p = int(e.mod.p[l]);
      int q[2][2], out[7];
#pragma unroll
      for (int c = 0; c < 4; ++c)
        q[c >> 1][c & 1] = centered_residue(x[c >> 1][c & 1].limb, x[c >> 1][c & 1].neg, e.mod, l);
      operands(e.side_b, q, p, out);
#pragma unroll
      for (int o = 0; o < 7; ++o)
        e.P[((int64_t(o) * e.mod.s + l) * e.hv + v) * e.hk + h] = int8_t(out[o]);
    }
  }
}
// X stored with the vector index contiguous: 32 x 32 tiles of binary64 are
// transposed in SMEM, then every thread encodes its elements one after another.
// Few registers per thread, so several blocks fit on an SM.
__global__ void __launch_bounds__(256) encode_transposed(Encode e) {
  __shared__ uint64_t tile[4][32][33]; // +1: conflict-free transposed reads
  const int tx = threadIdx.x, ty = threadIdx.y;
  // Neighbours along h run together: they fill the same cache lines of P.
  const int64_t h0 = int64_t(blockIdx.x) * 32;
  for (int64_t v0 = int64_t(blockIdx.y) * 32; v0 < e.hv; v0 += int64_t(gridDim.y) * 32) {
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int64_t vec = v0 + tx + (c >> 1) * e.hv;
      const bool in_v = v0 + tx < e.hv && vec < e.vectors;
#pragma unroll
      for (int u = ty; u < 32; u += 8) {
        const int64_t h = h0 + u, in = h + (c & 1) * e.hk;
        tile[c][tx][u] = in_v && h < e.hk && in < e.k ? e.X[vec + in * e.ld] : 0;
      }
    }
    __syncthreads();
    const int64_t h = h0 + tx;
    if (h < e.hk)
      for (int u = ty; u < 32; u += 8) {
        const int64_t v = v0 + u;
        if (v >= e.hv)
          break;
        Fixed x[4];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const int64_t vec = v + (c >> 1) * e.hv;
          x[c].neg = quantize_wide(tile[c][u][tx], vec < e.vectors ? e.exp[vec] : 0,
                                   x[c].limb);
        }
        for (int l = 0; l < e.mod.s; ++l) {
          const int p = int(e.mod.p[l]);
          int q[2][2], out[7];
#pragma unroll
          for (int c = 0; c < 4; ++c)
            q[c >> 1][c & 1] = centered_residue(x[c].limb, x[c].neg, e.mod, l);
          operands(e.side_b, q, p, out);
#pragma unroll
          for (int o = 0; o < 7; ++o)
            e.P[((int64_t(o) * e.mod.s + l) * e.hv + v) * e.hk + h] = int8_t(out[o]);
        }
      }
    __syncthreads();
  }
}
// Canonical residues of C11, C12, C21, C22 from the 7 products.
__device__ __forceinline__ void combine(const uint32_t (&m)[7], uint32_t p,
                                        uint32_t (&c)[4]) {
  const uint32_t u2 = addmod(m[0], m[5], p), u3 = addmod(u2, m[6], p);
  c[0] = addmod(m[0], m[1], p);
  c[1] = addmod(addmod(u2, m[4], p), m[2], p);
  c[2] = u3 >= m[3] ? u3 - m[3] : u3 + p - m[3];
  c[3] = addmod(u3, m[4], p);
}
__global__ void fold_kernel(basis::Table t, int l0, int count, int64_t hm, int64_t hn,
                            const uint8_t *__restrict__ Q, uint8_t *__restrict__ F) {
  const int64_t i = int64_t(blockIdx.x) * 256 + threadIdx.x;
  if (i >= hm)
    return;
  for (int64_t j = blockIdx.y; j < hn; j += gridDim.y)
    for (int l = 0; l < count; ++l) {
      uint32_t r[7], c[4];
#pragma unroll
      for (int o = 0; o < 7; ++o)
        r[o] = Q[((int64_t(o) * count + l) * hn + j) * hm + i];
      combine(r, t.moduli[l0 + l], c);
#pragma unroll
      for (int q = 0; q < 4; ++q)
        F[((int64_t(q) * t.s + l0 + l) * hn + j) * hm + i] = uint8_t(c[q]);
    }
}
template <int N, int Mode, bool Folded>
__global__ void __launch_bounds__(256)
crt_kernel(basis::Table t, CrtQuotient quot, int64_t m, int64_t n, int64_t hm, int64_t hn,
           const uint8_t *__restrict__ Q, const int32_t *__restrict__ a,
           const int32_t *__restrict__ b, uint64_t *__restrict__ C, int64_t ldc,
           Epilogue epi) {
  const int64_t i = int64_t(blockIdx.x) * 256 + threadIdx.x;
  if (i >= hm)
    return;
  for (int64_t j = blockIdx.y; j < hn; j += gridDim.y) {
    WideUint<N> sum[4]{};
    for (int l = 0; l < t.s; ++l) {
      uint32_t c[4];
      if constexpr (Folded) {
#pragma unroll
        for (int q = 0; q < 4; ++q)
          c[q] = Q[((int64_t(q) * t.s + l) * hn + j) * hm + i];
      } else {
        uint32_t r[7];
#pragma unroll
        for (int o = 0; o < 7; ++o)
          r[o] = Q[((int64_t(o) * t.s + l) * hn + j) * hm + i];
        combine(r, t.moduli[l], c);
      }
#pragma unroll
      for (int q = 0; q < 4; ++q)
        mul_add_small(sum[q], t.weights[l], c[q]);
    }
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int64_t gi = i + (q >> 1) * hm, gj = j + (q & 1) * hn;
      if (gi >= m || gj >= n)
        continue;
      const bool neg = arith::center(sum[q], t.P, quot);
      const uint64_t bits = pack_limbs(sum[q].limb, neg, a[gi] + b[gj]);
      uint64_t *dst = C + gj * ldc + gi;
      *dst = epilogue_apply<Mode>(epi, bits, Mode == 2 ? *dst : 0);
    }
  }
}
template <int N, bool Folded>
int launch_crt(cudaStream_t s, const basis::Table &t, int64_t m, int64_t n,
               int64_t hm, int64_t hn, const uint8_t *Q, const int32_t *a,
               const int32_t *b, double *C, int64_t ldc, const Epilogue &epi) {
  const dim3 grid(unsigned((hm + 255) / 256), unsigned(hn < 65535 ? hn : 65535));
  auto *out = reinterpret_cast<uint64_t *>(C);
  auto go = [&](auto kernel) {
    kernel<<<grid, 256, 0, s>>>(t, crt_quotient(t), m, n, hm, hn, Q, a, b, out, ldc, epi);
    return cudaGetLastError() == cudaSuccess ? 0 : 2;
  };
  return epi.mode == 0   ? go(crt_kernel<N, 0, Folded>)
         : epi.mode == 1 ? go(crt_kernel<N, 1, Folded>)
                         : go(crt_kernel<N, 2, Folded>);
}
} // namespace

int encode(cudaStream_t s, const basis::Table &t, bool side_b,
                  bool transposed, int64_t vectors, int64_t k, int64_t hv,
                  int64_t hk, const double *X, int64_t ld, const int32_t *exp,
                  int8_t *P) {
  if (vectors < 1 || k < 1 || !X || !exp || !P || t.s < 2 || t.s > basis::kMaxModuli)
    return 1;
  const Encode e{make_moduli(t), side_b, vectors, k, hv, hk, ld,
                 reinterpret_cast<const uint64_t *>(X), exp, P};
  auto cap = [](int64_t y) { return unsigned(y < 65535 ? y : 65535); };
  if (transposed)
    encode_transposed<<<dim3(unsigned((hk + 31) / 32), cap((hv + 31) / 32)),
                        dim3(32, 8), 0, s>>>(e);
  else
    encode_direct<<<dim3(unsigned((hk + kDirect - 1) / kDirect), cap(hv)),
                    kDirect, 0, s>>>(e);
  return cudaGetLastError() == cudaSuccess ? 0 : 2;
}

int products(cudaStream_t s, const basis::Table &t, const int *chunk,
                    int64_t hm, int64_t hn, int64_t hk, const int8_t *A,
                    const int8_t *B, uint8_t *Q) {
  for (int64_t o = 0; o < 7; ++o)
    if (int rc = modgemm_tn_batched(s, t.s, t.moduli, chunk, hm, hn, hk,
                                    A + o * t.s * hm * hk, B + o * t.s * hn * hk,
                                    Q + o * t.s * hm * hn, hm))
      return rc;
  return 0;
}

basis::Table part_of(const basis::Table &t, int l0, int count) {
  basis::Table p = t; // only s and moduli describe the part
  p.s = count;
  for (int l = 0; l < count; ++l)
    p.moduli[l] = t.moduli[l0 + l];
  return p;
}
int fold(cudaStream_t s, const basis::Table &t, int l0, int count, int64_t hm, int64_t hn,
         const uint8_t *Q, uint8_t *F) {
  if (l0 < 0 || count < 1 || l0 + count > t.s || hm < 1 || hn < 1 || !Q || !F)
    return 1;
  fold_kernel<<<dim3(unsigned((hm + 255) / 256), unsigned(hn < 65535 ? hn : 65535)), 256, 0, s>>>(
      t, l0, count, hm, hn, Q, F);
  return cudaGetLastError() == cudaSuccess ? 0 : 2;
}
int crt(cudaStream_t s, const basis::Table &t, int64_t m, int64_t n, int64_t hm,
        int64_t hn, const uint8_t *Q, const int32_t *a, const int32_t *b,
        double *C, int64_t ldc, const Epilogue &epi, bool folded) {
  if (m < 1 || n < 1 || ldc < m || !Q || !a || !b || !C || epi.mode < 0 ||
      epi.mode > 2 || t.crt_e_limbs < 1 || t.crt_e_limbs > basis::kMaxLimbs)
    return 1;
  int rc = 1;
  [&]<int... I>(std::integer_sequence<int, I...>) {
    ((t.crt_e_limbs == I + 1
          ? void(rc = folded ? launch_crt<I + 1, true>(s, t, m, n, hm, hn, Q, a, b, C, ldc, epi)
                             : launch_crt<I + 1, false>(s, t, m, n, hm, hn, Q, a, b, C, ldc, epi))
          : void()),
     ...);
  }(std::make_integer_sequence<int, basis::kMaxLimbs>{});
  return rc;
}
} // namespace residuum::sm120::strassen
