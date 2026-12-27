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
// Largest L <= k such that 2 L 2^bits < P: sums of that size are recovered. 0 if there is none.
inline int64_t longest_sum(const basis::Table &t, int bits, int64_t k) {
  if (bits < 0 || bits / 32 >= basis::kMaxLimbs)
    return 0;
  uint32_t u[basis::kMaxLimbs]{}, v[basis::kMaxLimbs]{1};
  u[bits / 32] = 1u << (bits % 32);
  int64_t good = 0;
  for (int64_t bad = k + 1; bad - good > 1;) {
    const int64_t mid = good + (bad - good) / 2;
    (certify(t, mid, u, v, basis::kMaxLimbs, 1).unique_crt ? good : bad) = mid;
  }
  return good;
}
} // namespace residuum::arith
