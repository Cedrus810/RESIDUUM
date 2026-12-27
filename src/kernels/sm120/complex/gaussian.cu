#include "gaussian.h"
#include "arithmetic/crt/crt_e.h"
#include "arithmetic/quantize/quantize.h"
#include "arithmetic/rns/moduli.h"
#include "arithmetic/rounding/binary64.h"
#include <type_traits>
namespace residuum::sm120::gaussian {
namespace {
using namespace residuum::arith;
struct Roots {
  uint32_t inv[basis::kMaxModuli];              // floor(2^32 / p)
  uint32_t g[basis::kMaxModuli], h[basis::kMaxModuli]; // root of -1 and p - g
  uint32_t cg[basis::kMaxModuli], ch[basis::kMaxModuli]; // c g and c h mod p, c = (p - 1) / 2
};
Roots make_roots(const basis::Table &t) {
  Roots r{};
  for (int l = 0; l < t.s; ++l) {
    const uint32_t p = t.moduli[l], g = basis::kGaussianRoots[t.s - 2][l], c = (p - 1) / 2;
    r.inv[l] = uint32_t((1ull << 32) / p);
    r.g[l] = g, r.h[l] = p - g;
    r.cg[l] = c * g % p, r.ch[l] = c * (p - g) % p;
  }
  return r;
}
// x + g y and x - g y, both centered + c, from digits of x and y. With X = x + c and Y = y + c
// in [0, p): X + g Y + c h = x + c + g y + c (g + h) and g + h = p; the sums stay below 2^17.
template <int kDigits>
__device__ __forceinline__ void residues(const int32_t (&x)[kDigits], const int32_t (&y)[kDigits],
                                         const ShiftedModuli &m, const Roots &r, int l,
                                         uint32_t *plus, uint32_t *minus) {
  const uint32_t X = shifted_residue(x, m, l), Y = shifted_residue(y, m, l), p = m.p[l];
  *plus = mod_u32(X + r.g[l] * Y + r.ch[l], p, r.inv[l]);
  *minus = mod_u32(X + r.h[l] * Y + r.cg[l], p, r.inv[l]);
}
template <int kDigits>
__device__ __forceinline__ void digits_of(uint64_t bits, int32_t a, int32_t (&d)[kDigits]) {
  uint32_t limb[4];
  const bool neg = quantize_wide(bits, a, limb);
  signed_digits(limb, neg, d);
}
constexpr int kColumnThreads = 128;
// Vectors are columns: four elements per thread, numbered through the whole matrix.
template <int kDigits>
__global__ void encode_columns(ShiftedModuli mod, Roots roots, int64_t k, int64_t len, int64_t count,
                               const uint64_t *__restrict__ X, int64_t ld,
                               const int32_t *__restrict__ exp, int exp_step, int conjugate,
                               int8_t *__restrict__ planes) {
  const int64_t per = len / 4, id = int64_t(blockIdx.x) * kColumnThreads + threadIdx.x;
  if (id >= per * count)
    return;
  const int64_t v = id / per, h = (id - v * per) * 4;
  const int32_t a = exp[v * exp_step];
  int32_t x[4][kDigits], y[4][kDigits];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const bool in = h + i < k;
    const uint64_t *z = X + 2 * (h + i + v * ld);
    digits_of(in ? z[0] : 0, a, x[i]);
    digits_of(in ? z[1] : 0, a, y[i]);
  }
  for (int l = 0; l < mod.s; ++l) {
    uint32_t w[2] = {0, 0};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      uint32_t plus, minus;
      residues(x[i], y[i], mod, roots, l, &plus, &minus);
      w[0] |= plus << (8 * i), w[1] |= minus << (8 * i);
    }
    const uint32_t c = mod.center[l] * 0x01010101u;
#pragma unroll
    for (int b = 0; b < 2; ++b) // conjugation exchanges the planes
      *reinterpret_cast<uint32_t *>(planes + ((2 * l + (b ^ conjugate)) * count + v) * len + h) =
          sub_bytes(w[b], c);
  }
}
// Vectors are rows: tiles of 32 rows x 32 columns, a word holds two moduli of one element.
// Neighbouring blocks fill the same cache lines of the planes.
template <int kDigits>
__global__ void encode_rows(ShiftedModuli mod, Roots roots, int64_t k, int64_t len, int64_t count,
                            const uint64_t *__restrict__ X, int64_t ld, const int32_t *__restrict__ exp,
                            int exp_step, int conjugate, int8_t *__restrict__ planes) {
  __shared__ uint32_t tile[32][33];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int64_t k0 = int64_t(blockIdx.x) * 32;
  const int row = tid / 8, q = tid % 8 * 4; // written by this thread
  for (int64_t v0 = int64_t(blockIdx.y) * 32; v0 < count; v0 += int64_t(gridDim.y) * 32) {
    const int64_t r = v0 + lane;
    const int32_t a = r < count ? exp[r * exp_step] : 0;
    int32_t x[4][kDigits], y[4][kDigits];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int64_t h = k0 + warp + i * 8;
      const bool in = r < count && h < k;
      const uint64_t *z = X + 2 * (r + h * ld);
      digits_of(in ? z[0] : 0, a, x[i]);
      digits_of(in ? z[1] : 0, a, y[i]);
    }
    for (int l = 0; l < mod.s; l += 2) {
      const bool two = l + 1 < mod.s;
      const uint32_t c = mod.center[l] * 0x0101u + (two ? mod.center[l + 1] * 0x01010000u : 0);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        uint32_t plus, minus, w;
        residues(x[i], y[i], mod, roots, l, &plus, &minus);
        w = plus | minus << 8;
        if (two) {
          residues(x[i], y[i], mod, roots, l + 1, &plus, &minus);
          w |= plus << 16 | minus << 24;
        }
        tile[lane][warp + i * 8] = sub_bytes(w, c);
      }
      __syncthreads();
      if (v0 + row < count && k0 + q < len) {
        uint32_t w[4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
          w[i] = tile[row][q + i];
#pragma unroll
        for (int b = 0; b < 4; ++b) {
          if (b >= 2 && !two)
            break;
          const uint32_t pick = uint32_t(b) | uint32_t(4 + b) << 4; // byte b of two words
          *reinterpret_cast<uint32_t *>(planes + ((2 * l + (b ^ conjugate)) * count + v0 + row) * len +
                                        k0 + q) =
              __byte_perm(__byte_perm(w[0], w[1], pick), __byte_perm(w[2], w[3], pick), 0x5410);
        }
      }
      __syncthreads();
    }
  }
}
constexpr int kCrtThreads = 256;
struct Halves { // (plus + minus) / 2 and (plus - minus) / (2 g) = (plus - minus) h / 2
  uint32_t inv[basis::kMaxModuli], half[basis::kMaxModuli], turn[basis::kMaxModuli];
};
template <int N, int Mode>
__global__ void crt_kernel(basis::Table t, Halves c, CrtQuotient quot, int64_t m, int64_t n,
                           const uint8_t *__restrict__ R, const int32_t *__restrict__ a,
                           const int32_t *__restrict__ b, uint64_t *__restrict__ C, int64_t ldc,
                           Epilogue epi) {
  const int64_t i = int64_t(blockIdx.x) * kCrtThreads + threadIdx.x;
  if (i >= m)
    return;
  const int32_t ai = a[2 * i];
  for (int64_t j = blockIdx.y; j < n; j += gridDim.y) {
    const uint8_t *r = R + j * m + i;
    WideUint<N> sum[2]{};
    for (int l = 0; l < t.s; ++l) {
      const uint32_t p = t.moduli[l], plus = r[2 * l * m * n], minus = r[(2 * l + 1) * m * n];
      mul_add_small(sum[0], t.weights[l], mod_u32((plus + minus) * c.half[l], p, c.inv[l]));
      mul_add_small(sum[1], t.weights[l], mod_u32((plus + p - minus) * c.turn[l], p, c.inv[l]));
    }
#pragma unroll
    for (int part = 0; part < 2; ++part) {
      const bool neg = center(sum[part], t.P, quot);
      const uint64_t bits = pack_limbs(sum[part].limb, neg, ai + b[j]);
      uint64_t *dst = C + j * ldc + 2 * i + part;
      *dst = epilogue_apply<Mode>(epi, bits, Mode == 2 ? *dst : 0);
    }
  }
}
int launched() { return cudaGetLastError() == cudaSuccess ? 0 : 2; }
} // namespace

int encode(cudaStream_t s, const basis::Table &t, bool rows, bool conjugate, int64_t count, int64_t k,
           const double *X, int64_t ld, const int32_t *exp, int exp_step, int bits, int8_t *planes) {
  ShiftedModuli mod;
  if (count <= 0 || k <= 0 || bits < 1 || bits > 127 || t.s < 2 || t.s > basis::kMaxGaussian ||
      reinterpret_cast<uintptr_t>(planes) % 16 || !make_shifted_moduli(t, &mod))
    return 1;
  const Roots roots = make_roots(t);
  const int64_t len = padded(k), groups = (len / 4 * count + kColumnThreads - 1) / kColumnThreads,
                tiles = (count + 31) / 32, wide = (len + 31) / 32;
  if ((rows ? wide : groups) > INT32_MAX)
    return 1;
  const auto *x = reinterpret_cast<const uint64_t *>(X);
  auto launch = [&](auto digits) {
    constexpr int D = decltype(digits)::value;
    if (rows)
      encode_rows<D><<<dim3(unsigned(wide), unsigned(tiles < 65535 ? tiles : 65535)), 256, 0, s>>>(
          mod, roots, k, len, count, x, ld, exp, exp_step, conjugate, planes);
    else
      encode_columns<D><<<unsigned(groups), kColumnThreads, 0, s>>>(mod, roots, k, len, count, x, ld,
                                                                    exp, exp_step, conjugate, planes);
  };
  if (bits < 64)
    launch(std::integral_constant<int, 4>{});
  else if (bits < 80)
    launch(std::integral_constant<int, 5>{});
  else if (bits < 96)
    launch(std::integral_constant<int, 6>{});
  else
    launch(std::integral_constant<int, 8>{});
  return launched();
}
int crt_pack(cudaStream_t s, const basis::Table &t, int64_t m, int64_t n, const uint8_t *R,
             const int32_t *a, const int32_t *b, double *C, int64_t ldc, const Epilogue &epi) {
  const int64_t gx = (m + kCrtThreads - 1) / kCrtThreads;
  if (epi.mode < 0 || epi.mode > 2 || t.s < 2 || t.s > basis::kMaxGaussian || m <= 0 || n <= 0 ||
      ldc < 2 * m || gx > INT32_MAX)
    return 1;
  const dim3 grid(unsigned(gx), unsigned(n < 65535 ? n : 65535));
  const CrtQuotient quot = crt_quotient(t);
  Halves c{};
  for (int l = 0; l < t.s; ++l) {
    const uint32_t p = t.moduli[l], half = (p + 1) / 2, g = basis::kGaussianRoots[t.s - 2][l];
    c.inv[l] = uint32_t((1ull << 32) / p);
    c.half[l] = half, c.turn[l] = (p - g) * half % p;
  }
  auto *out = reinterpret_cast<uint64_t *>(C);
  auto launch = [&](auto mode, auto limbs) {
    crt_kernel<decltype(limbs)::value, decltype(mode)::value><<<grid, kCrtThreads, 0, s>>>(
        t, c, quot, m, n, R, a, b, out, ldc, epi);
    return true;
  };
  auto sized = [&](auto mode) {
    switch (t.crt_e_limbs) {
    case 1: return launch(mode, std::integral_constant<int, 1>{});
    case 2: return launch(mode, std::integral_constant<int, 2>{});
    case 3: return launch(mode, std::integral_constant<int, 3>{});
    case 4: return launch(mode, std::integral_constant<int, 4>{});
    case 5: return launch(mode, std::integral_constant<int, 5>{});
    case 6: return launch(mode, std::integral_constant<int, 6>{});
    default: return false;
    }
  };
  const bool ok = epi.mode == 0   ? sized(std::integral_constant<int, 0>{})
                  : epi.mode == 1 ? sized(std::integral_constant<int, 1>{})
                                  : sized(std::integral_constant<int, 2>{});
  return ok ? launched() : 1;
}
} // namespace residuum::sm120::gaussian
