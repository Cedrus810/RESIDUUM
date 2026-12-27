#pragma once
// Residues of quantized values for all moduli of a basis, as the encoders need them.
#include "arithmetic/rns/basis.h"
#include "arithmetic/rounding/binary64.h"
namespace residuum::arith {
struct Moduli {
  int s;
  uint32_t p[basis::kMaxModuli];
  uint32_t inv[basis::kMaxModuli];       // floor(2^32 / p)
  uint32_t pow16[basis::kMaxModuli][8]; // 2^(16 i) mod p
};
inline Moduli make_moduli(const basis::Table &t) {
  Moduli m{};
  m.s = t.s;
  for (int l = 0; l < t.s; ++l) {
    const uint32_t p = t.moduli[l];
    m.p[l] = p;
    m.inv[l] = uint32_t((1ull << 32) / p);
    for (uint32_t i = 0, x = 1; i < 8; ++i, x = (x << 16) % p)
      m.pow16[l][i] = x;
  }
  return m;
}
// x % p for p in [3, 255]: the estimate floor(x * inv / 2^32) is the quotient or one less.
RESIDUUM_HD uint32_t mod_u32(uint32_t x, uint32_t p, uint32_t inv) {
#ifdef __CUDA_ARCH__
  const uint32_t q = __umulhi(x, inv);
#else
  const uint32_t q = uint32_t((uint64_t(x) * inv) >> 32);
#endif
  const uint32_t r = x - q * p;
  return r >= p ? r - p : r;
}
// Same value as residue_centered(limb, 4, neg, p[l]). One reduction whatever the width:
// eight 16-bit digits times residues below 2^8 stay below 2^27.
RESIDUUM_HD int centered_residue(const uint32_t (&limb)[4], bool neg, const Moduli &m, int l) {
  const uint32_t p = m.p[l];
  const uint32_t *w = m.pow16[l];
  uint32_t sum = (limb[0] & 0xffff) + (limb[0] >> 16) * w[1] + (limb[1] & 0xffff) * w[2] +
                 (limb[1] >> 16) * w[3];
  if (limb[2] | limb[3])
    sum += (limb[2] & 0xffff) * w[4] + (limb[2] >> 16) * w[5] + (limb[3] & 0xffff) * w[6] +
           (limb[3] >> 16) * w[7];
  const uint32_t r = mod_u32(sum, p, m.inv[l]);
  const int v = r > p / 2 ? int(r) - int(p) : int(r);
  return neg ? -v : v;
}
// The same residues for encoders that store several at once. X = sum d_i 2^(16 i) with signed
// digits |d_i| < 2^16, w_i = 2^(16 i) mod p, c = (p - 1) / 2, p in [17, 255].
//   Y = sum d_i w_i + M p + c, M p >= max |sum|: 0 <= Y < 2^28, Y mod p = centered residue + c.
//   floor(Y / p) = floor(Y inv / 2^36), inv = ceil(2^36 / p) < 2^32: the product is too large
//   by less than Y / 2^36 < 1/256 < 1/p.
struct ShiftedModuli {
  int s;
  uint32_t p[basis::kMaxModuli], inv[basis::kMaxModuli], bias[basis::kMaxModuli]; // M p + c
  uint32_t center[basis::kMaxModuli]; // c
  uint32_t w[basis::kMaxModuli][8];
};
inline bool make_shifted_moduli(const basis::Table &t, ShiftedModuli *out) {
  *out = {};
  out->s = t.s;
  for (int l = 0; l < t.s; ++l) {
    const uint32_t p = t.moduli[l];
    if (p < 17 || p > 255)
      return false;
    out->p[l] = p;
    out->inv[l] = uint32_t(((1ull << 36) + p - 1) / p);
    out->center[l] = (p - 1) / 2;
    out->bias[l] = (8 * 65535 * (p - 1) + p - 1) / p * p + out->center[l];
    for (uint32_t i = 0, x = 1; i < 8; ++i, x = (x << 16) % p)
      out->w[l][i] = x;
  }
  return true;
}
// Digits of a quantized value |x| <= 2^bits (rounding may reach 2^bits): kDigits > bits / 16.
template <int kDigits>
RESIDUUM_HD void signed_digits(const uint32_t (&limb)[4], bool neg, int32_t (&d)[kDigits]) {
  auto one = [&](uint32_t x) { return neg ? -int32_t(x) : int32_t(x); };
  d[0] = one(limb[0] & 0xffff), d[1] = one(limb[0] >> 16);
  d[2] = one(limb[1] & 0xffff), d[3] = one(limb[1] >> 16);
  if constexpr (kDigits > 4)
    d[4] = one(limb[2] & 0xffff);
  if constexpr (kDigits > 5)
    d[5] = one(limb[2] >> 16);
  if constexpr (kDigits > 6)
    d[6] = one(limb[3] & 0xffff), d[7] = one(limb[3] >> 16);
}
// Centered residue + center[l], in [0, p).
template <int kDigits>
RESIDUUM_HD uint32_t shifted_residue(const int32_t (&d)[kDigits], const ShiftedModuli &m, int l) {
  static_assert(kDigits == 4 || kDigits == 5 || kDigits == 6 || kDigits == 8);
  const uint32_t *w = m.w[l];
  uint32_t y = m.bias[l] + uint32_t(d[0]) + uint32_t(d[1]) * w[1] + uint32_t(d[2]) * w[2] +
               uint32_t(d[3]) * w[3];
  if constexpr (kDigits > 4)
    y += uint32_t(d[4]) * w[4];
  if constexpr (kDigits > 5)
    y += uint32_t(d[5]) * w[5];
  if constexpr (kDigits > 6)
    y += uint32_t(d[6]) * w[6] + uint32_t(d[7]) * w[7];
#ifdef __CUDA_ARCH__
  const uint32_t q = __umulhi(y, m.inv[l]) >> 4;
#else
  const uint32_t q = uint32_t((uint64_t(y) * m.inv[l]) >> 36);
#endif
  return y - q * m.p[l];
}
// x - y in every byte.
RESIDUUM_HD uint32_t sub_bytes(uint32_t x, uint32_t y) {
  return ((x | 0x80808080u) - (y & 0x7f7f7f7fu)) ^ ((x ^ ~y) & 0x80808080u);
}
} // namespace residuum::arith
