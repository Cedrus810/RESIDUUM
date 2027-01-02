#pragma once
#include "arithmetic/rns/basis.h"
#include "wide_uint.h"
namespace residuum::arith {
template <int N>
RESIDUUM_HD bool reconstruct(const basis::Table &t, const uint32_t *r,
                             uint32_t *out) {
  WideUint<N> s{};
  uint32_t bound = 0;
  for (int l = 0; l < t.s; ++l) {
    mul_add_small(s, t.weights[l], r[l]);
    bound += t.moduli[l] - 1;
  }
  bool neg = mod_center(s, t.P, bound);
  for (int i = 0; i < N; ++i)
    out[i] = s.limb[i];
  return neg;
}
// Constants for the quotient of S = sum r_l w_l by P. With b = bits(P), S has at
// most b + 13 bits because S < P * 24 * 254.
struct CrtQuotient {
  int32_t shift;  // b - 19, negative for tiny bases
  uint32_t recip; // floor(2^50 / (floor(P / 2^shift) + 1)) < 2^32
};
template <int N> RESIDUUM_HD uint32_t bits_at(const uint32_t *x, int shift) {
  if (shift < 0)
    return x[0] << -shift;
  const int w = shift >> 5, b = shift & 31;
  uint32_t lo = 0, hi = 0; // selected by comparison: indexing by w needs a stack
  for (int i = 0; i < N; ++i) {
    lo = i == w ? x[i] : lo;
    hi = i == w + 1 ? x[i] : hi;
  }
  return uint32_t((lo | uint64_t(hi) << 32) >> b);
}
inline CrtQuotient crt_quotient(const basis::Table &t) {
  const int shift = t.p_bits - 19;
  const uint64_t top = bits_at<basis::kMaxLimbs>(t.P, shift);
  return {shift, uint32_t((1ull << 50) / (top + 1))};
}
// Same result as reconstruct, without the bit-serial division. Let p be the top
// 19 bits of P (p >= 2^18) and x = floor(S / 2^shift) < 2^32. Then
//   0 <= S/P - x/(p+1) <= 1/p + (S/P)/(p+1) < 2^-18 + 2^-5,
// and truncating the reciprocal costs less than x / 2^50 <= 2^-18. The estimate
// is therefore floor(S/P) or one less: a single conditional subtraction is left.
template <int N>
RESIDUUM_HD bool center(WideUint<N> &s, const uint32_t *P, CrtQuotient c) {
  const uint32_t x = bits_at<N>(s.limb, c.shift);
#ifdef __CUDA_ARCH__
  const uint32_t q = __umulhi(x, c.recip) >> 18;
#else
  const uint32_t q = uint32_t(uint64_t(x) * c.recip >> 50);
#endif
  WideUint<N> d{};
  mul_add_small(d, P, q);
  s = difference<N>(s.limb, d.limb);
  if (compare(s.limb, P, N) >= 0)
    s = difference<N>(s.limb, P);
  d = difference<N>(P, s.limb);
  if (compare(s.limb, d.limb, N) <= 0)
    return false;
  s = d;
  return true;
}
// Valid generated tables only. Output capacity is t.crt_e_limbs.
inline bool crt_e(const basis::Table &t, const uint32_t *r, uint32_t *out) {
  using Fn = bool (*)(const basis::Table &, const uint32_t *, uint32_t *);
  static constexpr Fn dispatch[] = {
      reconstruct<1>, reconstruct<2>, reconstruct<3>, reconstruct<4>,
      reconstruct<5>, reconstruct<6>, reconstruct<7>};
  static_assert(sizeof(dispatch) / sizeof(Fn) == basis::kMaxLimbs);
  return dispatch[t.crt_e_limbs - 1](t, r, out);
}
} // namespace residuum::arith
