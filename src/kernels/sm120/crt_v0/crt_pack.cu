#include "crt_pack.h"
#include "arithmetic/crt/crt_e.h"
#include "arithmetic/rounding/binary64.h"

namespace residuum::sm120 {
namespace {

using namespace residuum::arith;

constexpr int kCrtThreads = 256;

template <int N>
__global__ void crt_pack_kernel(basis::Table t, int64_t m, int64_t n,
                                const uint8_t *__restrict__ R,
                                const int32_t *__restrict__ a,
                                const int32_t *__restrict__ b,
                                uint64_t *__restrict__ C, int64_t ldc) {
  int64_t i = int64_t(blockIdx.x) * kCrtThreads + threadIdx.x;
  if (i >= m)
    return;
  int64_t plane_stride = m * n;
  int32_t ai = a[i];
  for (int64_t j = blockIdx.y; j < n; j += gridDim.y) {
    uint32_t r[basis::kMaxModuli];
    int64_t elem = j * m + i;
    for (int l = 0; l < t.s; ++l)
      r[l] = R[int64_t(l) * plane_stride + elem];
    uint32_t limbs[N];
    bool neg = reconstruct<N>(t, r, limbs);
    C[j * ldc + i] = pack_rne(limbs, N, neg, ai + b[j]);
  }
}

} // namespace

int crt_pack(cudaStream_t s, const basis::Table &t, int64_t m, int64_t n,
             const uint8_t *R, const int32_t *a, const int32_t *b, double *C,
             int64_t ldc) {
  if (t.s < 2 || t.s > basis::kMaxModuli || t.crt_e_limbs < 1 ||
      t.crt_e_limbs > basis::kMaxLimbs || m <= 0 || n <= 0 || ldc < m || !R ||
      !a || !b || !C)
    return 1;
  int64_t gx = (m + kCrtThreads - 1) / kCrtThreads;
  int64_t gy = n < 65535 ? n : 65535;
  if (gx > INT32_MAX)
    return 1;
  dim3 grid(static_cast<unsigned>(gx), static_cast<unsigned>(gy));
  dim3 block(kCrtThreads);
  auto *out = reinterpret_cast<uint64_t *>(C);
  switch (t.crt_e_limbs) {
  case 1:
    crt_pack_kernel<1><<<grid, block, 0, s>>>(t, m, n, R, a, b, out, ldc);
    break;
  case 2:
    crt_pack_kernel<2><<<grid, block, 0, s>>>(t, m, n, R, a, b, out, ldc);
    break;
  case 3:
    crt_pack_kernel<3><<<grid, block, 0, s>>>(t, m, n, R, a, b, out, ldc);
    break;
  case 4:
    crt_pack_kernel<4><<<grid, block, 0, s>>>(t, m, n, R, a, b, out, ldc);
    break;
  case 5:
    crt_pack_kernel<5><<<grid, block, 0, s>>>(t, m, n, R, a, b, out, ldc);
    break;
  case 6:
    crt_pack_kernel<6><<<grid, block, 0, s>>>(t, m, n, R, a, b, out, ldc);
    break;
  case 7:
    crt_pack_kernel<7><<<grid, block, 0, s>>>(t, m, n, R, a, b, out, ldc);
    break;
  default:
    return 1;
  }
  return cudaGetLastError() == cudaSuccess ? 0 : 2;
}

} // namespace residuum::sm120
