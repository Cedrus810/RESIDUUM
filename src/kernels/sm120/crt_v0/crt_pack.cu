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

template <int N, int Mode>
__global__ void crt_pack2_kernel(basis::Table t, CrtQuotient quot, int64_t m, int64_t n,
                                 const uint8_t *__restrict__ R,
                                 const int32_t *__restrict__ a,
                                 const int32_t *__restrict__ b,
                                 uint64_t *__restrict__ C, int64_t ldc,
                                 Epilogue epi) {
  int64_t i = (int64_t(blockIdx.x) * kCrtThreads + threadIdx.x) * 2;
  if (i >= m)
    return;
  int64_t plane_stride = m * n;
  int2 ai = *reinterpret_cast<const int2 *>(a + i);
  for (int64_t j = blockIdx.y; j < n; j += gridDim.y) {
    int64_t elem = j * m + i;
    WideUint<N> s0{}, s1{};
#pragma unroll 4
    for (int l = 0; l < t.s; ++l) {
      uint16_t r2 = *reinterpret_cast<const uint16_t *>(R + int64_t(l) * plane_stride + elem);
      const uint32_t *w = t.weights[l];
      mul_add_small(s0, w, r2 & 0xffu);
      mul_add_small(s1, w, r2 >> 8);
    }
    int32_t bj = b[j];
    bool neg0 = center(s0, t.P, quot);
    bool neg1 = center(s1, t.P, quot);
    uint64_t t0 = pack_limbs(s0.limb, neg0, ai.x + bj);
    uint64_t t1 = pack_limbs(s1.limb, neg1, ai.y + bj);
    auto *dst = reinterpret_cast<ulonglong2 *>(C + j * ldc + i);
    if constexpr (Mode == 2) {
      ulonglong2 old = *dst;
      *dst = make_ulonglong2(epilogue_apply<Mode>(epi, t0, old.x),
                             epilogue_apply<Mode>(epi, t1, old.y));
    } else {
      *dst = make_ulonglong2(epilogue_apply<Mode>(epi, t0, 0),
                             epilogue_apply<Mode>(epi, t1, 0));
    }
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
  const bool vec2 = !part && (m & 1) == 0 && (ldc & 1) == 0 &&
                    (reinterpret_cast<uintptr_t>(R) & 1) == 0 &&
                    (reinterpret_cast<uintptr_t>(a) & 7) == 0 &&
                    (reinterpret_cast<uintptr_t>(C) & 15) == 0;
  int64_t gx = vec2 ? (m / 2 + kCrtThreads - 1) / kCrtThreads
                    : (m + kCrtThreads - 1) / kCrtThreads;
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
    auto run = [&](auto limbs_c) {
      constexpr int L = decltype(limbs_c)::value;
      if constexpr (M < kPart) {
        if (vec2) {
          crt_pack2_kernel<L, M><<<grid, block, 0, s>>>(t, quot, m, n, R, a, b, out, ldc, epi);
          return;
        }
      }
      crt_pack_kernel<L, M><<<grid, block, 0, s>>>(t, quot, m, n, R, a, b, out, ldc, epi, to);
    };
    switch (t.crt_e_limbs) {
    case 1: run(std::integral_constant<int, 1>{}); break;
    case 2: run(std::integral_constant<int, 2>{}); break;
    case 3: run(std::integral_constant<int, 3>{}); break;
    case 4: run(std::integral_constant<int, 4>{}); break;
    case 5: run(std::integral_constant<int, 5>{}); break;
    case 6: run(std::integral_constant<int, 6>{}); break;
    case 7: run(std::integral_constant<int, 7>{}); break;
    default: return 1;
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
