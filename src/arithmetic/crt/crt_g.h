#pragma once
#include "arithmetic/rns/basis.h"
namespace residuum::arith {
// Independent mixed-radix check. Solve for each digit by exact small search.
// For odd radices the digits of (P-1)/2 are exactly floor(p_i/2).
inline bool crt_g(const basis::Table &t, const uint32_t *r, uint32_t *out) {
  uint32_t digits[basis::kMaxModuli]{};
  bool neg = false;
  for (int i = 0; i < t.s; ++i) {
    unsigned p = t.moduli[i], v = r[i];
    for (int j = 0; j < i; ++j) {
      v = (v + p * 256 - digits[j]) % p;
      while (v % t.moduli[j])
        v += p;
      v /= t.moduli[j];
    }
    digits[i] = v;
    if (v != p / 2)
      neg = v > p / 2;
  }
  for (int j = 0; j < t.crt_e_limbs; ++j)
    out[j] = 0;
  // For negative results evaluate (P-1-z), then add one.
  for (int i = t.s - 1; i >= 0; --i) {
    uint64_t carry = neg ? t.moduli[i] - 1 - digits[i] : digits[i];
    for (int j = 0; j < t.crt_e_limbs; ++j) {
      carry += uint64_t(out[j]) * t.moduli[i];
      out[j] = uint32_t(carry);
      carry >>= 32;
    }
  }
  if (neg)
    for (int j = 0; j < t.crt_e_limbs; ++j)
      if (++out[j])
        break;
  return neg;
}
} // namespace residuum::arith
