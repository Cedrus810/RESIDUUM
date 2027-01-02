#pragma once
// FP32 operands as three INT8 slices (D3 design, docs/plans/2026-12-28-fp32-d3-design.md).
// Every vector v (a row of op(A), a column of op(B)) has one power of two e:
//   v[h] = 2^e (d0[h] + d1[h] 2^-8 + d2[h] 2^-16) + rounding,  digits in [-128, 127].
// The scaled element is rounded once to an integer of at most 8355711 = 127 (2^16 + 2^8 + 1) and
// split with carries, as in experiments/2026-12-28_fp32_slices/reference.py.
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
namespace residuum::sm120::fp32 {
// count vectors of length k, three planes one after the other: slice s of element h of vector v is
// planes[(s * count + v) * pitch + h].
struct Sliced {
  int8_t *planes;
  int32_t *exp;
  int count, k;
  int64_t pitch; // bytes, a multiple of 16 for the TMA
  __host__ __device__ int64_t plane() const { return int64_t(count) * pitch; }
};
constexpr int64_t pitch_of(int64_t k) { return (k + 63) & ~int64_t(63); }
constexpr int kThreads = 256;
// How far the elements of the vectors spread, for accurate() below. peak^2 = K |v|_inf^2 / |v|_2^2 of a vector, in units of 2^-16. Sums of integers: the
// verdict does not depend on the order in which they are added.
struct Spread {
  unsigned long long sum, most; // of peak^2 over the nonzero vectors
  uint32_t nonzero, nonfinite; // vectors; 1 if there is an Inf or NaN, the slices are then meaningless
};
// Six products leave out terms of the order 2^-24 |a|_inf |b|_inf sqrt(K). Next to the error of
// native SGEMM they are small as long as peak(a) peak(b) / sqrt(K) is: at most 1/2 for the root mean
// squares over the vectors and 2 for the largest ones. Of 420 random products of 28 kinds none that
// passed had more than 2.0 times the RMS error of FP32 accumulation; normal data of 512 or more
// terms always passed, log-normal factors e^N(0,1) on both sides never. A single row can still be
// up to 7.8 times worse. Measured: experiments/2026-12-29_fp32_d3/calibrate.md.
constexpr double kMeanSpread = 0.5, kTopSpread = 2;
inline bool accurate(const Spread &a, const Spread &b, int k) {
  if (a.nonfinite || b.nonfinite)
    return false;
  if (!a.nonzero || !b.nonzero)
    return true; // the product is 0
  const double unit = 0x1p-16, mean = double(a.sum) * unit / a.nonzero * (double(b.sum) * unit / b.nonzero) / k,
               top = double(a.most) * unit * (double(b.most) * unit) / k;
  return mean <= kMeanSpread * kMeanSpread && top <= kTopSpread * kTopSpread;
}
constexpr uint32_t kInf = 0x7f800000u;

// Unit exponent of the integer. In whole bits: big / 8355711 would leave the range of normal floats
// for small vectors. The largest element becomes an integer from 4177856 to 8355711.
__host__ __device__ inline int unit_exponent(float big) {
  if (!(big > 0))
    return 0;
  int e;
  const float m = frexpf(big, &e); // big = m 2^e, 1/2 <= m < 1
  return m * 8388608.f < 8355711.f ? e - 23 : e - 22; // both sides exact
}
struct Digits {
  int8_t d[3];
};
__host__ __device__ inline Digits split(int32_t n) {
  const int32_t d2 = ((n + 128) & 255) - 128;
  n = (n - d2) >> 8;
  const int32_t d1 = ((n + 128) & 255) - 128;
  return {int8_t((n - d1) >> 8), int8_t(d1), int8_t(d2)};
}
// 15 bits of a scaled element are enough for the spread; 2^34 squares fit.
__device__ __forceinline__ uint32_t coarse(int32_t n) { return uint32_t(n < 0 ? -n : n) >> 8; }
// Scratch of one vector.
struct Vector {
  unsigned long long squares;
  uint32_t top; // 0 if the vector is, kBad if it is not finite
};
constexpr uint32_t kBad = ~0u;
// One block adds up all of them: atomics of every vector on one address would queue up.
static __global__ __launch_bounds__(1024)
void spread_kernel(const Vector *__restrict__ x, int n, int k, Spread *__restrict__ out) {
  __shared__ Spread s_part[32];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  Spread s{};
  auto add = [&](const Spread &o) {
    s.sum += o.sum, s.most = max(s.most, o.most), s.nonzero += o.nonzero, s.nonfinite |= o.nonfinite;
  };
  auto across = [&] {
    for (int off = 16; off; off >>= 1)
      add({__shfl_xor_sync(~0u, s.sum, off), __shfl_xor_sync(~0u, s.most, off), __shfl_xor_sync(~0u, s.nonzero, off),
           __shfl_xor_sync(~0u, s.nonfinite, off)});
  };
  for (int v = tid; v < n; v += 1024) {
    const uint32_t top = x[v].top;
    if (top == kBad) {
      s.nonfinite = 1;
    } else if (top) {
      const auto peak = (unsigned long long)(float(top * top) * float(k) / float(x[v].squares) * 65536.f);
      add({peak, peak, 1, 0});
    }
  }
  across();
  if (!lane)
    s_part[warp] = s;
  __syncthreads();
  if (warp)
    return;
  s = s_part[lane];
  across();
  if (!lane)
    *out = s;
}
__device__ __forceinline__ uint32_t magnitude(float x) { return __float_as_uint(x) & 0x7fffffffu; }

// Vectors are rows: one block of 256 threads each.
static __global__ __launch_bounds__(kThreads)
void pack_rows_kernel(const float *__restrict__ X, int64_t ld, Sliced out, Vector *__restrict__ scratch) {
  __shared__ uint32_t s_max[kThreads / 32];
  __shared__ uint64_t s_sum[kThreads / 32];
  const int v = blockIdx.x, tid = threadIdx.x, k = out.k;
  X += v * ld;
  uint32_t most = 0; // magnitudes compare like their bits, and NaN is above everything
  for (int h = tid; h < k; h += kThreads)
    most = max(most, magnitude(X[h]));
  for (int off = 16; off; off >>= 1)
    most = max(most, __shfl_xor_sync(~0u, most, off));
  if (!(tid & 31))
    s_max[tid >> 5] = most;
  __syncthreads();
#pragma unroll
  for (int w = 0; w < kThreads / 32; ++w)
    most = max(most, s_max[w]);
  const bool bad = most >= kInf;
  if (bad)
    most = 0;
  const int unit = unit_exponent(__uint_as_float(most));
  if (!tid)
    out.exp[v] = unit + 16;
  int8_t *const p = out.planes + v * out.pitch;
  const int64_t plane = out.plane();
  uint64_t sum = 0;
  for (int h = tid; h < k; h += kThreads) {
    const int32_t n = __float2int_rn(ldexpf(X[h], -unit));
    const Digits d = split(n);
    p[h] = d.d[0], p[h + plane] = d.d[1], p[h + 2 * plane] = d.d[2];
    sum += coarse(n) * coarse(n);
  }
  for (int off = 16; off; off >>= 1)
    sum += __shfl_xor_sync(~0u, (unsigned long long)sum, off);
  if (!(tid & 31))
    s_sum[tid >> 5] = sum;
  __syncthreads();
  if (tid)
    return;
#pragma unroll
  for (int w = 1; w < kThreads / 32; ++w)
    sum += s_sum[w];
  scratch[v] = {sum, bad ? kBad : coarse(__float2int_rn(ldexpf(__uint_as_float(most), -unit)))};
}

// Vectors are columns of the row-major X: maxima of 256 rows at a time ...
static __global__ __launch_bounds__(kThreads)
void column_max_kernel(const float *__restrict__ X, int64_t ld, int k, int n, uint32_t *__restrict__ most) {
  __shared__ uint32_t s_max[8][32];
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, j = blockIdx.x * 32 + lane,
            end = min(k, int(blockIdx.y + 1) * 256);
  uint32_t m = 0;
  if (j < n)
    for (int h = blockIdx.y * 256 + w; h < end; h += 8)
      m = max(m, magnitude(X[h * ld + j]));
  s_max[w][lane] = m;
  __syncthreads();
  if (w || j >= n)
    return;
#pragma unroll
  for (int i = 1; i < 8; ++i)
    m = max(m, s_max[i][lane]);
  atomicMax(most + j, m);
}
static __global__ void column_exponent_kernel(uint32_t *__restrict__ io, int n, Vector *__restrict__ scratch) {
  const int j = blockIdx.x * kThreads + threadIdx.x;
  if (j >= n)
    return;
  uint32_t m = io[j];
  const bool bad = m >= kInf;
  if (bad)
    m = 0;
  const int unit = unit_exponent(__uint_as_float(m));
  io[j] = uint32_t(unit + 16);
  scratch[j] = {0, bad ? kBad : coarse(__float2int_rn(ldexpf(__uint_as_float(m), -unit)))};
}
// ... then 32 x 32 tiles, transposed.
static __global__ __launch_bounds__(kThreads)
void pack_columns_kernel(const float *__restrict__ X, int64_t ld, Sliced out, Vector *__restrict__ scratch) {
  __shared__ int8_t s_d[3][32][33];
  __shared__ uint64_t s_sum[8][32];
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, n = out.count, k = out.k,
            j0 = blockIdx.x * 32, h0 = blockIdx.y * 32, j = j0 + lane;
  const int unit = j < n ? out.exp[j] - 16 : 0;
  uint64_t sum = 0;
#pragma unroll
  for (int i = w; i < 32; i += 8) {
    const int32_t e = h0 + i < k && j < n ? __float2int_rn(ldexpf(X[(h0 + i) * ld + j], -unit)) : 0;
    const Digits d = split(e);
    sum += coarse(e) * coarse(e);
#pragma unroll
    for (int s = 0; s < 3; ++s)
      s_d[s][i][lane] = d.d[s];
  }
  s_sum[w][lane] = sum;
  __syncthreads();
  if (!w && j < n) {
#pragma unroll
    for (int i = 1; i < 8; ++i)
      sum += s_sum[i][lane];
    atomicAdd(&scratch[j].squares, (unsigned long long)sum);
  }
  if (h0 + lane >= k)
    return;
#pragma unroll
  for (int i = w; i < 32; i += 8)
    if (j0 + i < n)
#pragma unroll
      for (int s = 0; s < 3; ++s)
        out.planes[s * out.plane() + (j0 + i) * out.pitch + h0 + lane] = s_d[s][lane][i];
}

// X is row-major with leading dimension ld: out.count x out.k if the vectors are rows, else
// out.k x out.count. scratch: out.count elements. Fills *spread (device memory).
// Returns 0, 1 for a bad argument, 2 for a failed launch.
static inline int pack(cudaStream_t s, bool rows, const float *X, int64_t ld, const Sliced &out, Spread *spread,
                Vector *scratch) {
  if (out.count < 1 || out.k < 1 || out.pitch < out.k || out.pitch % 16 || !X || !spread || !scratch ||
      ld < (rows ? out.k : out.count))
    return 1;
  cudaGetLastError(); // an older error, a failed cudaMalloc for one, is not a failed launch
  if (rows) {
    pack_rows_kernel<<<out.count, kThreads, 0, s>>>(X, ld, out, scratch);
  } else {
    auto *most = reinterpret_cast<uint32_t *>(out.exp);
    if (cudaMemsetAsync(most, 0, size_t(out.count) * 4, s))
      return 2;
    const unsigned columns = unsigned(out.count + 31) / 32;
    column_max_kernel<<<dim3(columns, unsigned(out.k + 255) / 256), kThreads, 0, s>>>(X, ld, out.k, out.count, most);
    column_exponent_kernel<<<(out.count + kThreads - 1) / kThreads, kThreads, 0, s>>>(most, out.count, scratch);
    pack_columns_kernel<<<dim3(columns, unsigned(out.k + 31) / 32), kThreads, 0, s>>>(X, ld, out, scratch);
  }
  spread_kernel<<<1, 1024, 0, s>>>(scratch, out.count, out.k, spread);
  return cudaGetLastError() == cudaSuccess ? 0 : 2;
}
} // namespace residuum::sm120::fp32
