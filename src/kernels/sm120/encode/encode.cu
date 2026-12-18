#include "encode.h"
#include "arithmetic/quantize/quantize.h"
#include "arithmetic/rns/residue.h"

namespace residuum::sm120 {
namespace {

using namespace residuum::arith;

struct ModuliParam {
  int s;
  uint32_t p[basis::kMaxModuli];
  uint32_t inv[basis::kMaxModuli];    // floor(2^32 / p)
  uint32_t pow32[basis::kMaxModuli];  // 2^32 mod p
};

static ModuliParam make_moduli_param(const basis::Table &t) {
  ModuliParam m{};
  m.s = t.s;
  for (int l = 0; l < t.s; ++l) {
    uint32_t p = t.moduli[l];
    m.p[l] = p;
    m.inv[l] = uint32_t((1ULL << 32) / p);
    m.pow32[l] = uint32_t((1ULL << 32) % p);
  }
  return m;
}

// Exact x % p for odd p in [3, 255] and any uint32_t x, using zero divisions.
__device__ __forceinline__ uint32_t fast_mod_u32(uint32_t x, uint32_t p,
                                                 uint32_t inv) {
  uint32_t q = __umulhi(x, inv);
  uint32_t r = x - q * p;
  if (r >= p)
    r -= p;
  return r;
}

__device__ __forceinline__ int8_t fast_residue_centered(const uint32_t *limbs,
                                                        bool neg, uint32_t p,
                                                        uint32_t inv,
                                                        uint32_t pow32) {
  uint32_t r = 0;
  if (limbs[2] | limbs[3]) {
    r = fast_mod_u32(limbs[3], p, inv);
    r = fast_mod_u32(r * pow32 + fast_mod_u32(limbs[2], p, inv), p, inv);
    r = fast_mod_u32(r * pow32 + fast_mod_u32(limbs[1], p, inv), p, inv);
    r = fast_mod_u32(r * pow32 + fast_mod_u32(limbs[0], p, inv), p, inv);
  } else if (limbs[1]) {
    r = fast_mod_u32(limbs[1], p, inv);
    r = fast_mod_u32(r * pow32 + fast_mod_u32(limbs[0], p, inv), p, inv);
  } else {
    r = fast_mod_u32(limbs[0], p, inv);
  }
  int v = r > p / 2 ? int(r) - int(p) : int(r);
  return int8_t(neg ? -v : v);
}

constexpr int kEncodeThreads = 256;

__global__ void encode_kernel(int which, ModuliParam mod, int64_t rows,
                              int64_t cols, const uint64_t *__restrict__ X,
                              int64_t ld, const int32_t *__restrict__ exp,
                              int8_t *__restrict__ planes) {
  int64_t r = int64_t(blockIdx.x) * kEncodeThreads + threadIdx.x;
  if (r >= rows)
    return;
  int64_t plane_stride = rows * cols;
  for (int64_t c = blockIdx.y; c < cols; c += gridDim.y) {
    uint64_t b = X[r + c * ld];
    int32_t a = exp[which == 0 ? r : c];
    uint32_t limbs[4]{};
    bool neg = quantize_one(b, a, limbs, 4);

    int64_t elem_offset = c * rows + r;
    for (int l = 0; l < mod.s; ++l) {
      planes[int64_t(l) * plane_stride + elem_offset] =
          fast_residue_centered(limbs, neg, mod.p[l], mod.inv[l], mod.pow32[l]);
    }
  }
}

// Coalesced 32x32 tile transpose encode for A (ColMajor M x K -> RowMajor M x K per plane)
__global__ void encode_a_rowmajor_kernel(ModuliParam mod, int64_t m, int64_t k,
                                         const uint64_t *__restrict__ A,
                                         int64_t lda,
                                         const int32_t *__restrict__ exp,
                                         int8_t *__restrict__ planes) {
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
        negs[u] = quantize_one(A[r + c * lda], a, limbs[u], 4);
      } else {
        negs[u] = false;
        limbs[u][0] = limbs[u][1] = limbs[u][2] = limbs[u][3] = 0;
      }
    }

    for (int l = 0; l < mod.s; ++l) {
      uint32_t p = mod.p[l], inv = mod.inv[l], pw = mod.pow32[l];
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        tile[tx][ty + u * 8] =
            fast_residue_centered(limbs[u], negs[u], p, inv, pw);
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

} // namespace

int encode_matrix(cudaStream_t s, int which, const basis::Table &t,
                  int64_t rows, int64_t cols, const double *X, int64_t ld,
                  const int32_t *exp, int8_t *planes) {
  if ((which != 0 && which != 1) || t.s < 2 || t.s > basis::kMaxModuli ||
      rows <= 0 || cols <= 0 || ld < rows || !X || !exp || !planes)
    return 1;
  int64_t grid_x = (rows + kEncodeThreads - 1) / kEncodeThreads;
  int64_t grid_y = cols < 65535 ? cols : 65535;
  if (grid_x > INT32_MAX)
    return 1;

  ModuliParam mod = make_moduli_param(t);
  dim3 grid(static_cast<unsigned>(grid_x), static_cast<unsigned>(grid_y));
  dim3 block(kEncodeThreads);
  encode_kernel<<<grid, block, 0, s>>>(
      which, mod, rows, cols, reinterpret_cast<const uint64_t *>(X), ld, exp,
      planes);
  return cudaGetLastError() == cudaSuccess ? 0 : 2;
}

int encode_matrix_a_rowmajor(cudaStream_t s, const basis::Table &t, int64_t m,
                             int64_t k, const double *A, int64_t lda,
                             const int32_t *exp, int8_t *planes) {
  if (t.s < 2 || t.s > basis::kMaxModuli || m <= 0 || k <= 0 || lda < m || !A ||
      !exp || !planes)
    return 1;
  int64_t gx = (m + 31) / 32;
  int64_t gy = (k + 31) / 32;
  if (gy > 65535)
    gy = 65535;
  if (gx > INT32_MAX)
    return 1;

  ModuliParam mod = make_moduli_param(t);
  dim3 grid(static_cast<unsigned>(gx), static_cast<unsigned>(gy));
  dim3 block(32, 8);
  encode_a_rowmajor_kernel<<<grid, block, 0, s>>>(
      mod, m, k, reinterpret_cast<const uint64_t *>(A), lda, exp, planes);
  return cudaGetLastError() == cudaSuccess ? 0 : 2;
}

} // namespace residuum::sm120
