#pragma once
#include "arithmetic/common/hd.h"
namespace residuum::arith {
template <int N> struct WideUint {
  uint32_t limb[N];
};
RESIDUUM_HD int compare(const uint32_t *a, const uint32_t *b, int n) {
  while (n) {
    --n;
    if (a[n] != b[n])
      return a[n] > b[n] ? 1 : -1;
  }
  return 0;
}
template <int N>
RESIDUUM_HD void mul_add_small(WideUint<N> &acc, const uint32_t *w,
                               uint32_t r) {
  uint64_t carry = 0;
  for (int i = 0; i < N; ++i) {
    carry += uint64_t(w[i]) * r + acc.limb[i];
    acc.limb[i] = uint32_t(carry);
    carry >>= 32;
  }
}
template <int N>
RESIDUUM_HD WideUint<N> difference(const uint32_t *a, const uint32_t *b) {
  WideUint<N> out{};
  uint64_t borrow = 0;
  for (int i = 0; i < N; ++i) {
    uint64_t d = uint64_t(a[i]) - b[i] - borrow;
    out.limb[i] = uint32_t(d);
    borrow = d >> 63;
  }
  return out;
}
// The table guarantees S < P*sum_pm1 < 2^(32N). For each binary
// quotient digit, P*bit <= P*sum_pm1 fits, and we only subtract
// from a larger or equal S. Finally 0 <= S < P so P-S also fits.
template <int N>
RESIDUUM_HD bool mod_center(WideUint<N> &s, const uint32_t *P,
                            uint32_t sum_pm1) {
  uint32_t bit = 1;
  while (bit <= sum_pm1 / 2)
    bit *= 2;
  for (; bit; bit >>= 1) {
    WideUint<N> d{};
    mul_add_small(d, P, bit);
    if (compare(s.limb, d.limb, N) >= 0)
      s = difference<N>(s.limb, d.limb);
  }
  auto complement = difference<N>(P, s.limb);
  if (compare(s.limb, complement.limb, N) <= 0)
    return false;
  s = complement;
  return true;
}
} // namespace residuum::arith
