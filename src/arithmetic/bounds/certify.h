#pragma once
#include "arithmetic/crt/wide_uint.h"
#include "arithmetic/rns/basis.h"
#include "arithmetic/rounding/binary64.h"
namespace residuum::arith {
struct Certificate {
  bool unique_crt;
  int u_bits, v_bits;
  int chunk[basis::kMaxModuli];
};
namespace detail {
// Schoolbook product, disjoint zero-initialized output of na+nb limbs.
// (B-1)^2 + 2(B-1) = B^2-1 for B=2^32.
inline void multiply(const uint32_t *a, int na, const uint32_t *b, int nb,
                     uint32_t *dst) {
  for (int i = 0; i < na; ++i) {
    uint64_t carry = 0;
    for (int j = 0; j < nb; ++j) {
      carry += uint64_t(a[i]) * b[j] + dst[i + j];
      dst[i + j] = uint32_t(carry);
      carry >>= 32;
    }
    dst[i + nb] = uint32_t(carry);
  }
}
} // namespace detail
inline Certificate certify(const basis::Table &t, int64_t k, const uint32_t *u,
                           const uint32_t *v, int n, int align) {
  Certificate c{};
  if (k <= 0 || n <= 0 || n > basis::kMaxLimbs || align <= 0)
    return c;
  for (int i = 0; i < t.s; ++i) {
    c.chunk[i] = int(t.safe_k[i]) / align * align;
    if (!c.chunk[i])
      return c;
  }
  c.u_bits = bit_length(u, n);
  c.v_bits = bit_length(v, n);
  constexpr int L = basis::kMaxLimbs;
  uint32_t uv[2 * L]{}, bound[2 * L + 2]{}, p[2 * L + 2]{};
  for (int i = 0; i < L; ++i)
    p[i] = t.P[i];
  uint32_t twice[] = {uint32_t(uint64_t(k) * 2), uint32_t(uint64_t(k) >> 31)};
  detail::multiply(u, n, v, n, uv);
  detail::multiply(uv, 2 * n, twice, 2, bound);
  c.unique_crt = compare(p, bound, 2 * L + 2) > 0;
  return c;
}
} // namespace residuum::arith
