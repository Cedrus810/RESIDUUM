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
