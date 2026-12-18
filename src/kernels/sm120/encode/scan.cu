#include "encode.h"
#include "arithmetic/crt/wide_uint.h"
#include "arithmetic/quantize/quantize.h"
#include <algorithm>

namespace residuum::sm120 {
namespace {

using namespace residuum::arith;

constexpr int kScanThreads = 256;

__device__ __forceinline__ VecStats warp_reduce_stats(VecStats v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    VecStats o;
    o.emax = __shfl_down_sync(0xffffffffu, v.emax, offset);
    o.lsb_min = __shfl_down_sync(0xffffffffu, v.lsb_min, offset);
    o.all_zero = __shfl_down_sync(0xffffffffu, int(v.all_zero), offset) != 0;
    v = stats_merge(v, o);
  }
  return v;
}

__device__ __forceinline__ uint64_t warp_reduce_max_u64(uint64_t v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    uint64_t o = __shfl_down_sync(0xffffffffu, v, offset);
    if (o > v)
      v = o;
  }
  return v;
}

// One block per vector (row for which==0, col for which==1).
// For q <= 64, |X| <= 2^q - 1 < 2^64 (for q >= 53; and <= 2^q <= 2^52 for q <= 52),
// so umax fits in uint64_t and is reduced lock-free via atomicMax in the same kernel.
template <bool ComputeUmax64>
__global__ void scan_stats_kernel(int which, int64_t rows, int64_t cols,
                                  const uint64_t *__restrict__ X, int64_t ld,
                                  int q, ScanResult out) {
  int64_t vec = blockIdx.x;
  int64_t len = which == 0 ? cols : rows;
  int tid = threadIdx.x;

  VecStats st{};
  unsigned nonfinite = 0;
  for (int64_t h = tid; h < len; h += kScanThreads) {
    int64_t idx = which == 0 ? (vec + h * ld) : (h + vec * ld);
    uint64_t b = X[idx];
    if (classify(b) >= FpClass::Inf) {
      nonfinite = 1;
    } else {
      stats_accumulate(st, b);
    }
  }

  st = warp_reduce_stats(st);
  nonfinite = __any_sync(0xffffffffu, nonfinite);

  __shared__ int32_t s_emax[8];
  __shared__ int32_t s_lsb[8];
  __shared__ int32_t s_zero[8];
  __shared__ unsigned s_nf[8];
  __shared__ int32_t s_exp;

  int lane = tid & 31;
  int warp = tid >> 5;
  if (lane == 0) {
    s_emax[warp] = st.emax;
    s_lsb[warp] = st.lsb_min;
    s_zero[warp] = st.all_zero ? 1 : 0;
    s_nf[warp] = nonfinite;
  }
  __syncthreads();

  if (tid == 0) {
    VecStats total{};
    unsigned any_nf = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      VecStats ws{s_emax[w], s_lsb[w], s_zero[w] != 0};
      total = stats_merge(total, ws);
      any_nf |= s_nf[w];
    }
    bool ex = false;
    int32_t a = scale_exponent(total, q, &ex);
    out.exp[vec] = a;
    out.exact[vec] = ex ? 1u : 0u;
    s_exp = a;
    if (any_nf)
      atomicOr(out.flags, 1u);
  }
  __syncthreads();

  if constexpr (ComputeUmax64) {
    int32_t a = s_exp;
    uint64_t local_max = 0;
    for (int64_t h = tid; h < len; h += kScanThreads) {
      int64_t idx = which == 0 ? (vec + h * ld) : (h + vec * ld);
      uint64_t b = X[idx];
      if (classify(b) >= FpClass::Inf)
        continue;
      uint32_t limbs[4]{};
      quantize_one(b, a, limbs, 4);
      uint64_t mag = uint64_t(limbs[0]) | (uint64_t(limbs[1]) << 32);
      if (mag > local_max)
        local_max = mag;
    }
    local_max = warp_reduce_max_u64(local_max);
    __shared__ uint64_t s_max[8];
    if (lane == 0)
      s_max[warp] = local_max;
    __syncthreads();
    if (tid == 0) {
      uint64_t blk_max = 0;
#pragma unroll
      for (int w = 0; w < 8; ++w)
        if (s_max[w] > blk_max)
          blk_max = s_max[w];
      if (blk_max)
        atomicMax(reinterpret_cast<unsigned long long *>(out.umax),
                  static_cast<unsigned long long>(blk_max));
    }
  }
}

// Exact 128-bit umax reduction for q > 64 (single CTA, zero locks, zero scratch).
__global__ void scan_umax128_kernel(int which, int64_t rows, int64_t cols,
                                    const uint64_t *__restrict__ X, int64_t ld,
                                    const int32_t *__restrict__ exp,
                                    uint32_t *__restrict__ umax) {
  int tid = threadIdx.x;
  int64_t total = rows * cols;
  uint32_t best[4]{};
  for (int64_t linear = tid; linear < total; linear += kScanThreads) {
    int64_t r = linear % rows;
    int64_t c = linear / rows;
    uint64_t b = X[r + c * ld];
    if (classify(b) >= FpClass::Inf)
      continue;
    int32_t a = exp[which == 0 ? r : c];
    uint32_t limbs[4]{};
    quantize_one(b, a, limbs, 4);
    if (compare(limbs, best, 4) > 0) {
#pragma unroll
      for (int k = 0; k < 4; ++k)
        best[k] = limbs[k];
    }
  }
  __shared__ uint32_t s_best[kScanThreads][4];
#pragma unroll
  for (int k = 0; k < 4; ++k)
    s_best[tid][k] = best[k];
  __syncthreads();
  for (int stride = kScanThreads / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      if (compare(s_best[tid + stride], s_best[tid], 4) > 0) {
#pragma unroll
        for (int k = 0; k < 4; ++k)
          s_best[tid][k] = s_best[tid + stride][k];
      }
    }
    __syncthreads();
  }
  if (tid == 0) {
#pragma unroll
    for (int k = 0; k < 4; ++k)
      umax[k] = s_best[0][k];
  }
}

} // namespace

int scan_matrix(cudaStream_t s, int which, int64_t rows, int64_t cols,
                const double *X, int64_t ld, int q, ScanResult out) {
  if ((which != 0 && which != 1) || rows <= 0 || cols <= 0 || ld < rows ||
      q < 1 || q > 127 || !X || !out.exp || !out.exact || !out.umax ||
      !out.flags)
    return 1;
  int64_t count = which == 0 ? rows : cols;
  if (count > INT32_MAX)
    return 1;

  if (cudaMemsetAsync(out.umax, 0, 4 * sizeof(uint32_t), s) != cudaSuccess)
    return 2;
  if (cudaMemsetAsync(out.flags, 0, sizeof(uint32_t), s) != cudaSuccess)
    return 2;

  const auto *xbits = reinterpret_cast<const uint64_t *>(X);
  dim3 grid(static_cast<unsigned>(count));
  dim3 block(kScanThreads);
  if (q <= 64) {
    scan_stats_kernel<true><<<grid, block, 0, s>>>(which, rows, cols, xbits, ld,
                                                   q, out);
  } else {
    scan_stats_kernel<false><<<grid, block, 0, s>>>(which, rows, cols, xbits,
                                                    ld, q, out);
    scan_umax128_kernel<<<1, block, 0, s>>>(which, rows, cols, xbits, ld,
                                            out.exp, out.umax);
  }
  return cudaGetLastError() == cudaSuccess ? 0 : 2;
}

} // namespace residuum::sm120
