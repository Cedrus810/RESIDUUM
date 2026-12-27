#pragma once
#include "arithmetic/rounding/binary64.h"
namespace residuum::arith {
struct VecStats {
  int32_t emax = 0, lsb_min = 0;
  bool all_zero = true;
};
RESIDUUM_HD VecStats stats_merge(VecStats a, VecStats b) {
  if (a.all_zero)
    return b;
  if (b.all_zero)
    return a;
  return {a.emax > b.emax ? a.emax : b.emax,
          a.lsb_min < b.lsb_min ? a.lsb_min : b.lsb_min, false};
}
RESIDUUM_HD void stats_accumulate(VecStats &s, uint64_t bits) {
  auto [sm, e] = decode(bits);
  if (!sm)
    return;
  uint64_t v = sm < 0 ? -sm : sm;
  s = stats_merge(s, {e + width(v) - 1, e + width(v & -v) - 1, false});
}
RESIDUUM_HD int32_t scale_exponent(VecStats s, int q, bool *exact) {
  int floor = s.emax + 1 - q;
  *exact = s.all_zero || floor <= s.lsb_min;
  return s.all_zero ? 0 : (*exact ? s.lsb_min : floor);
}
// Finite inputs, scale from the vector statistics, capacity >= q+1 bits.
RESIDUUM_HD bool quantize_one(uint64_t bits, int32_t a, uint32_t *limbs,
                              int n) {
  auto [sm, e] = decode(bits);
  uint64_t m = sm < 0 ? -sm : sm;
  int r = a - e;
  if (r > 53)
    m = 0;
  else if (r > 0) {
    uint64_t half = 1ull << (r - 1), rem = m & ((half << 1) - 1);
    m >>= r;
    m += rem > half || (rem == half && (m & 1));
  }
  uint32_t src[] = {uint32_t(m), uint32_t(m >> 32)};
  for (int i = 0; i < n; ++i)
    limbs[i] = window(src, 2, 32 * i + (r < 0 ? r : 0));
  return sm < 0 && m;
}
// quantize_one with 4 limbs, without indexing by a variable (see pack_words).
RESIDUUM_HD bool quantize_wide(uint64_t bits, int32_t a, uint32_t (&limbs)[4]) {
  const auto [sm, e] = decode(bits);
  uint64_t lo = sm < 0 ? -sm : sm, hi = 0;
  const int r = a - e;
  if (r > 53) {
    lo = 0;
  } else if (r > 0) {
    const uint64_t half = 1ull << (r - 1), rem = lo & ((half << 1) - 1);
    lo >>= r;
    lo += rem > half || (rem == half && (lo & 1));
  }
  const bool nonzero = lo;
  if (r < 0) {
    const int up = -r;
    hi = up < 64 ? lo >> (64 - up) : up < 128 ? lo << (up - 64) : 0;
    lo = up < 64 ? lo << up : 0;
  }
  limbs[0] = uint32_t(lo), limbs[1] = uint32_t(lo >> 32);
  limbs[2] = uint32_t(hi), limbs[3] = uint32_t(hi >> 32);
  return sm < 0 && nonzero;
}
} // namespace residuum::arith
