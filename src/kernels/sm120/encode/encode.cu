#include "encode.h"
#include "arithmetic/crt/accumulate.h"
#include "arithmetic/quantize/quantize.h"
#include "arithmetic/rns/moduli.h"
#include <type_traits>

namespace residuum::sm120 {
namespace {

using namespace residuum::arith;

constexpr int kEncodeThreads = 256;

__device__ __forceinline__ uint64_t dense_part(uint64_t x, int32_t a, int cut) {
  return cut && (x << 1) && top_exponent(x) >= a + cut ? 0 : x;
}

__global__ void encode_kernel(int which, Moduli mod, int64_t rows,
                              int64_t cols, const uint64_t *__restrict__ X,
                              int64_t ld, const int32_t *__restrict__ exp,
                              int8_t *__restrict__ planes, int cut) {
  int64_t r = int64_t(blockIdx.x) * kEncodeThreads + threadIdx.x;
  if (r >= rows)
    return;
  int64_t plane_stride = rows * cols;
  for (int64_t c = blockIdx.y; c < cols; c += gridDim.y) {
    uint64_t b = X[r + c * ld];
    int32_t a = exp[which == 0 ? r : c];
    uint32_t limbs[4]{};
    bool neg = quantize_wide(dense_part(b, a, cut), a, limbs);

    int64_t elem_offset = c * rows + r;
    for (int l = 0; l < mod.s; ++l) {
      planes[int64_t(l) * plane_stride + elem_offset] =
          int8_t(centered_residue(limbs, neg, mod, l));
    }
  }
}

// Coalesced 32x32 tile transpose encode for A (ColMajor M x K -> RowMajor M x K per plane)
__global__ void encode_a_rowmajor_kernel(Moduli mod, int64_t m, int64_t k,
                                         const uint64_t *__restrict__ A,
                                         int64_t lda,
                                         const int32_t *__restrict__ exp,
                                         int8_t *__restrict__ planes, int cut) {
  __shared__ int8_t tile[32][33]; // +1 padding avoids bank conflicts on transpose
  int tx = threadIdx.x; // 0..31
  int ty = threadIdx.y; // 0..7 (4 rows per thread)
  int64_t m0 = int64_t(blockIdx.x) * 32;
  int64_t plane_stride = m * k;

  for (int64_t k0 = int64_t(blockIdx.y) * 32; k0 < k;
       k0 += int64_t(gridDim.y) * 32) {
    // Quantize 4 elements per thread (coalesced read along M = tx)
    uint32_t limbs[4][4];
    bool negs[4];
    int64_t r = m0 + tx;
    int32_t a = (r < m) ? exp[r] : 0;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      int64_t c = k0 + ty + u * 8;
      if (r < m && c < k) {
        negs[u] = quantize_wide(dense_part(A[r + c * lda], a, cut), a, limbs[u]);
      } else {
        negs[u] = false;
        limbs[u][0] = limbs[u][1] = limbs[u][2] = limbs[u][3] = 0;
      }
    }

    for (int l = 0; l < mod.s; ++l) {
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        tile[tx][ty + u * 8] = int8_t(centered_residue(limbs[u], negs[u], mod, l));
      }
      __syncthreads();
      // Coalesced write along K (tx = k offset, ty + u*8 = m offset)
      int64_t gk = k0 + tx;
      if (gk < k) {
        int8_t *plane = planes + int64_t(l) * plane_stride;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          int64_t gm = m0 + ty + u * 8;
          if (gm < m)
            plane[gm * k + gk] = tile[ty + u * 8][tx];
        }
      }
      __syncthreads();
    }
  }
}

// The two kernels above with fewer instructions and wide stores, for a contiguous dimension
// (K) that is a multiple of 16 and 16-byte aligned planes. Same bytes. kDigits: 16-bit digits
// of the quantized values. Blocks are small so that short problems reach every SM.
constexpr int kPackThreads = 128, kPackEach = 8;

// Vectors are columns. A thread owns kPackEach consecutive elements; the groups are numbered
// through the whole matrix, so no thread idles at the end of a column.
template <int kDigits>
__global__ void encode_packed_kernel(ShiftedModuli mod, int64_t k, int64_t count,
                                     const uint64_t *__restrict__ X, int64_t ld,
                                     const int32_t *__restrict__ exp,
                                     int8_t *__restrict__ planes, int cut) {
  const int64_t per = k / kPackEach, g = int64_t(blockIdx.x) * kPackThreads + threadIdx.x;
  if (g >= per * count)
    return;
  const int64_t v = g / per, h = (g - v * per) * kPackEach;
  const int32_t a = exp[v];
  int32_t d[kPackEach][kDigits];
#pragma unroll
  for (int i = 0; i < kPackEach; ++i) {
    uint32_t limb[4];
    const bool neg = quantize_wide(dense_part(X[h + i + v * ld], a, cut), a, limb);
    signed_digits(limb, neg, d[i]);
  }
  for (int l = 0; l < mod.s; ++l) {
    uint32_t w[2] = {0, 0};
#pragma unroll
    for (int i = 0; i < kPackEach; ++i)
      w[i / 4] += shifted_residue(d[i], mod, l) << (8 * (i % 4));
    const uint32_t c = mod.center[l] * 0x01010101u;
    *reinterpret_cast<uint2 *>(planes + (int64_t(l) * count + v) * k + h) =
        make_uint2(sub_bytes(w[0], c), sub_bytes(w[1], c));
  }
}

// Vectors are rows: tiles of 32 rows x 64 columns. One word holds an element's residues of
// four moduli, so there are two barriers per four moduli. Blocks that are neighbours along K
// run together: they fill the same cache lines of the planes.
template <int kDigits>
__global__ void encode_turned_kernel(ShiftedModuli mod, int64_t m, int64_t k,
                                     const uint64_t *__restrict__ A, int64_t lda,
                                     const int32_t *__restrict__ exp,
                                     int8_t *__restrict__ planes, int cut) {
  __shared__ uint32_t tile[32][65]; // odd rows: no bank conflicts while filling it
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int64_t k0 = int64_t(blockIdx.x) * 64;
  const int row = tid / 8, q = tid % 8 * 8; // written by this thread
  for (int64_t m0 = int64_t(blockIdx.y) * 32; m0 < m; m0 += int64_t(gridDim.y) * 32) {
    const int64_t r = m0 + lane;
    const int32_t a = r < m ? exp[r] : 0;
    int32_t d[8][kDigits];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int64_t c = k0 + warp + i * 8;
      uint32_t limb[4];
      const bool neg =
          quantize_wide(r < m && c < k ? dense_part(A[r + c * lda], a, cut) : 0, a, limb);
      signed_digits(limb, neg, d[i]);
    }
    for (int l = 0; l < mod.s; l += 4) {
      uint32_t center = 0;
#pragma unroll
      for (int j = 0; j < 4; ++j)
        if (l + j < mod.s)
          center |= mod.center[l + j] << (8 * j);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        uint32_t w = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j)
          if (l + j < mod.s)
            w += shifted_residue(d[i], mod, l + j) << (8 * j);
        tile[lane][warp + i * 8] = sub_bytes(w, center);
      }
      __syncthreads();
      if (m0 + row < m && k0 + q < k) {
        uint32_t w[8];
#pragma unroll
        for (int i = 0; i < 8; ++i)
          w[i] = tile[row][q + i];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          if (l + j >= mod.s)
            break;
          const uint32_t pick = uint32_t(j) | uint32_t(4 + j) << 4; // byte j of two words
          auto four = [&](int i) {
            return __byte_perm(__byte_perm(w[i], w[i + 1], pick),
                               __byte_perm(w[i + 2], w[i + 3], pick), 0x5410);
          };
          *reinterpret_cast<uint2 *>(planes + (int64_t(l + j) * m + m0 + row) * k + k0 + q) =
              make_uint2(four(0), four(4));
        }
      }
      __syncthreads();
    }
  }
}

// Digits for |x| <= 2^bits, and whether the packed kernels apply.
int digits_for(int bits) { return bits < 64 ? 4 : bits < 80 ? 5 : bits < 96 ? 6 : 8; }
bool packs(const basis::Table &t, int64_t k, const int8_t *planes, ShiftedModuli *mod) {
  return k % 16 == 0 && reinterpret_cast<uintptr_t>(planes) % 16 == 0 && make_shifted_moduli(t, mod);
}
template <class F> auto with_digits(int bits, const F &f) {
  switch (digits_for(bits)) {
  case 4: return f(std::integral_constant<int, 4>{});
  case 5: return f(std::integral_constant<int, 5>{});
  case 6: return f(std::integral_constant<int, 6>{});
  default: return f(std::integral_constant<int, 8>{});
  }
}

} // namespace

int encode_matrix(cudaStream_t s, int which, const basis::Table &t,
                  int64_t rows, int64_t cols, const double *X, int64_t ld,
                  const int32_t *exp, int8_t *planes, int cut, int bits) {
  if ((which != 0 && which != 1) || t.s < 2 || t.s > basis::kMaxModuli ||
      rows <= 0 || cols <= 0 || ld < rows || !X || !exp || !planes)
    return 1;
  int64_t grid_x = (rows + kEncodeThreads - 1) / kEncodeThreads;
  int64_t grid_y = cols < 65535 ? cols : 65535;
  if (grid_x > INT32_MAX)
    return 1;

  Moduli mod = make_moduli(t);
  ShiftedModuli packed;
  const int64_t blocks = (rows / kPackEach * cols + kPackThreads - 1) / kPackThreads;
  if (which == 1 && blocks <= INT32_MAX && packs(t, rows, planes, &packed)) {
    with_digits(bits, [&](auto digits) {
      encode_packed_kernel<digits()><<<unsigned(blocks), kPackThreads, 0, s>>>(
          packed, rows, cols, reinterpret_cast<const uint64_t *>(X), ld, exp, planes, cut);
    });
    return cudaGetLastError() == cudaSuccess ? 0 : 2;
  }
  dim3 grid(static_cast<unsigned>(grid_x), static_cast<unsigned>(grid_y));
  dim3 block(kEncodeThreads);
  encode_kernel<<<grid, block, 0, s>>>(
      which, mod, rows, cols, reinterpret_cast<const uint64_t *>(X), ld, exp,
      planes, cut);
  return cudaGetLastError() == cudaSuccess ? 0 : 2;
}

int encode_matrix_a_rowmajor(cudaStream_t s, const basis::Table &t, int64_t m,
                             int64_t k, const double *A, int64_t lda,
                             const int32_t *exp, int8_t *planes, int cut, int bits) {
  if (t.s < 2 || t.s > basis::kMaxModuli || m <= 0 || k <= 0 || lda < m || !A ||
      !exp || !planes)
    return 1;
  int64_t gx = (m + 31) / 32;
  int64_t gy = (k + 31) / 32;
  if (gy > 65535)
    gy = 65535;
  if (gx > INT32_MAX)
    return 1;

  Moduli mod = make_moduli(t);
  ShiftedModuli packed;
  if (packs(t, k, planes, &packed)) {
    const dim3 tiles(unsigned((k + 63) / 64), unsigned(gx < 65535 ? gx : 65535));
    with_digits(bits, [&](auto digits) {
      encode_turned_kernel<digits()><<<tiles, 256, 0, s>>>(
          packed, m, k, reinterpret_cast<const uint64_t *>(A), lda, exp, planes, cut);
    });
    return cudaGetLastError() == cudaSuccess ? 0 : 2;
  }
  dim3 grid(static_cast<unsigned>(gx), static_cast<unsigned>(gy));
  dim3 block(32, 8);
  encode_a_rowmajor_kernel<<<grid, block, 0, s>>>(
      mod, m, k, reinterpret_cast<const uint64_t *>(A), lda, exp, planes, cut);
  return cudaGetLastError() == cudaSuccess ? 0 : 2;
}

} // namespace residuum::sm120
