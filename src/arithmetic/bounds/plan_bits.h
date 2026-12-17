#pragma once
#include "certify.h"
namespace residuum::arith {
struct BitBudget {
  int qa, qb;
  bool ok;
};
inline BitBudget plan_bits(const basis::Table &t, int64_t k) {
  if (k <= 0)
    return {};
  // Largest b with 2K * 2^b < P starts at the bit-length difference.
  int b = bit_length(t.P, basis::kMaxLimbs) - width(uint64_t(k) * 2);
  if (b < 2)
    return {};
  uint32_t u[basis::kMaxLimbs]{}, v[basis::kMaxLimbs]{1};
  u[b / 32] = 1u << (b % 32);
  if (!certify(t, k, u, v, basis::kMaxLimbs, 1).unique_crt)
    --b;
  return {b / 2, b - b / 2, b >= 2};
}
} // namespace residuum::arith
