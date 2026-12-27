#include "dgemm.h"

namespace residuum::blas {
namespace {

constexpr int kScaleThreads = 256;

// ZeroFill: D = +0 without reading C (beta == 0, B-book Task 17 table).
template <bool ZeroFill>
__global__ void scale_c_kernel(int64_t m, int64_t n, double beta,
                               uint64_t *__restrict__ C, int64_t ldc) {
  int64_t i = int64_t(blockIdx.x) * kScaleThreads + threadIdx.x;
  if (i >= m)
    return;
  for (int64_t j = blockIdx.y; j < n; j += gridDim.y) {
    uint64_t *dst = C + j * ldc + i;
    if constexpr (ZeroFill)
      *dst = 0;
    else
      *dst = static_cast<uint64_t>(__double_as_longlong(__dmul_rn(
          beta, __longlong_as_double(static_cast<long long>(*dst)))));
  }
}

} // namespace

int scale_c(cudaStream_t s, int64_t m, int64_t n, double beta, double *C,
            int64_t ldc) {
  if (m < 0 || n < 0 || ldc < (m > 1 ? m : 1))
    return int(M1Status::InvalidValue);
  if (m == 0 || n == 0 || beta == 1.0)
    return int(M1Status::Ok);
  if (!C)
    return int(M1Status::InvalidValue);
  int64_t gx = (m + kScaleThreads - 1) / kScaleThreads;
  int64_t gy = n < 65535 ? n : 65535;
  if (gx > INT32_MAX)
    return int(M1Status::InvalidValue);
  dim3 grid(static_cast<unsigned>(gx), static_cast<unsigned>(gy));
  auto *out = reinterpret_cast<uint64_t *>(C);
  if (beta == 0.0)
    scale_c_kernel<true><<<grid, kScaleThreads, 0, s>>>(m, n, beta, out, ldc);
  else
    scale_c_kernel<false><<<grid, kScaleThreads, 0, s>>>(m, n, beta, out, ldc);
  return cudaGetLastError() == cudaSuccess ? int(M1Status::Ok)
                                           : int(M1Status::ExecutionFailed);
}

} // namespace residuum::blas
