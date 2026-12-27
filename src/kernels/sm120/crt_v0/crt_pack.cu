#include "crt_pack.h"
#include "arithmetic/crt/crt_e.h"
#include "arithmetic/rounding/binary64.h"
#include "arithmetic/rounding/epilogue.h"
#include <type_traits>

namespace residuum::sm120 {
namespace {

using namespace residuum::arith;

constexpr int kCrtThreads = 256;
constexpr int kPart = 3; // Mode: a term of a PartialSum, the epilogue mode is read at run time

template <int N, int Mode>
__global__ void crt_pack_kernel(basis::Table t, CrtQuotient quot, int64_t m, int64_t n,
                                const uint8_t *__restrict__ R,
                                const int32_t *__restrict__ a,
                                const int32_t *__restrict__ b,
                                uint64_t *__restrict__ C, int64_t ldc,
                                Epilogue epi, PartialSum part) {
  int64_t i = int64_t(blockIdx.x) * kCrtThreads + threadIdx.x;
  if (i >= m)
    return;
  int64_t plane_stride = m * n;
  int32_t ai = a[i];
  for (int64_t j = blockIdx.y; j < n; j += gridDim.y) {
    int64_t elem = j * m + i;
    WideUint<N> sum{};
    for (int l = 0; l < t.s; ++l)
      mul_add_small(sum, t.weights[l], R[int64_t(l) * plane_stride + elem]);
    bool neg = center(sum, t.P, quot);
    uint64_t *dst = C + j * ldc + i;
    if constexpr (Mode == kPart) {
      partial_store(part, j * part.ld + i, partial_from_limbs(sum.limb, neg, ai + b[j]), epi, dst);
      continue;
    }
    uint64_t tbits = pack_limbs(sum.limb, neg, ai + b[j]);
    if constexpr (Mode == 2)
      *dst = epilogue_apply<Mode>(epi, tbits, *dst);
    else if constexpr (Mode < 2)
      *dst = epilogue_apply<Mode>(epi, tbits, 0);
  }
}

} // namespace

int crt_pack(cudaStream_t s, const basis::Table &t, int64_t m, int64_t n,
             const uint8_t *R, const int32_t *a, const int32_t *b, double *C,
             int64_t ldc, const Epilogue &epi, const PartialSum *part) {
  if (epi.mode < 0 || epi.mode > 2 || (part && (!part->sum || part->ld < m)))
    return 1;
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
  const CrtQuotient quot = crt_quotient(t);
  const PartialSum to = part ? *part : PartialSum{};
  auto launch = [&](auto mode_c) -> int {
    constexpr int M = decltype(mode_c)::value;
    switch (t.crt_e_limbs) {
    case 1:
      crt_pack_kernel<1, M><<<grid, block, 0, s>>>(t, quot, m, n, R, a, b, out, ldc, epi,
                                                       to);
      break;
    case 2:
      crt_pack_kernel<2, M><<<grid, block, 0, s>>>(t, quot, m, n, R, a, b, out, ldc, epi,
                                                       to);
      break;
    case 3:
      crt_pack_kernel<3, M><<<grid, block, 0, s>>>(t, quot, m, n, R, a, b, out, ldc, epi,
                                                       to);
      break;
    case 4:
      crt_pack_kernel<4, M><<<grid, block, 0, s>>>(t, quot, m, n, R, a, b, out, ldc, epi,
                                                       to);
      break;
    case 5:
      crt_pack_kernel<5, M><<<grid, block, 0, s>>>(t, quot, m, n, R, a, b, out, ldc, epi,
                                                       to);
      break;
    case 6:
      crt_pack_kernel<6, M><<<grid, block, 0, s>>>(t, quot, m, n, R, a, b, out, ldc, epi,
                                                       to);
      break;
    case 7:
      crt_pack_kernel<7, M><<<grid, block, 0, s>>>(t, quot, m, n, R, a, b, out, ldc, epi,
                                                       to);
      break;
    default:
      return 1;
    }
    return 0;
  };
  int rc = part            ? launch(std::integral_constant<int, kPart>{})
           : epi.mode == 0 ? launch(std::integral_constant<int, 0>{})
           : epi.mode == 1 ? launch(std::integral_constant<int, 1>{})
                           : launch(std::integral_constant<int, 2>{});
  if (rc)
    return rc;
  return cudaGetLastError() == cudaSuccess ? 0 : 2;
}

} // namespace residuum::sm120
