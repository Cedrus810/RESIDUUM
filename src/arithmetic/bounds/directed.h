#pragma once
// Non-negative floating values with a 64-bit significand whose operations round
// up. Used only on the left-hand side of "bound <= tolerance", so rounding can
// turn a provable contract into an unprovable one, never the reverse.
#include "arithmetic/rounding/binary64.h"
namespace residuum::arith {
struct Up { // value m * 2^e, m == 0 or bit 63 of m set
  uint64_t m;
  int32_t e;
};
RESIDUUM_HD Up up_make(uint64_t m, int32_t e) { // exact
  if (!m)
    return {0, 0};
  int s = 64 - width(m);
  return {m << s, e - s};
}
RESIDUUM_HD bool up_less(Up a, Up b) {
  if (!a.m || !b.m)
    return !a.m && b.m;
  return a.e != b.e ? a.e < b.e : a.m < b.m;
}
RESIDUUM_HD Up up_shift(Up a, int32_t s) { // exact a * 2^s
  return a.m ? Up{a.m, a.e + s} : a;
}
RESIDUUM_HD Up up_mul(Up a, Up b) {
  if (!a.m || !b.m)
    return {0, 0};
  uint64_t al = uint32_t(a.m), ah = a.m >> 32, bl = uint32_t(b.m),
           bh = b.m >> 32;
  uint64_t ll = al * bl, lh = al * bh, hl = ah * bl;
  uint64_t mid = (ll >> 32) + uint32_t(lh) + uint32_t(hl);
  uint64_t hi = ah * bh + (lh >> 32) + (hl >> 32) + (mid >> 32);
  uint64_t lo = (mid << 32) | uint32_t(ll);
  int32_t e = a.e + b.e + 64;
  if (!(hi >> 63)) { // product >= 2^126, so one shift normalizes
    hi = (hi << 1) | (lo >> 63);
    lo <<= 1;
    --e;
  }
  if (lo && !++hi)
    return {1ull << 63, e + 1};
  return {hi, e};
}
RESIDUUM_HD Up up_add(Up a, Up b) {
  if (!a.m)
    return b;
  if (!b.m)
    return a;
  if (a.e < b.e) {
    Up t = a;
    a = b;
    b = t;
  }
  int64_t d = int64_t(a.e) - b.e;
  uint64_t lo = d >= 64 ? 1 : (b.m >> d) + (d && (b.m & ((1ull << d) - 1)));
  uint64_t sum = a.m + lo;
  if (sum >= a.m)
    return {sum, a.e};
  // Carry out: value 2^64 + sum, halved with the lost bit rounded up.
  return {(1ull << 63) + (sum >> 1) + (sum & 1), a.e + 1};
}
// Upper bound of 1 / v for v > 0.
RESIDUUM_HD Up up_recip(uint64_t v) {
  Up a = up_make(v, 0);
  if (a.m == 1ull << 63)
    return {1ull << 63, -a.e - 126};
  // ceil(2^127 / m) lies in (2^63, 2^64) because m is in (2^63, 2^64).
  uint64_t rem = 1ull << 63, q = 0; // 2^63 < m: first 64 quotient bits are zero
  for (int i = 0; i < 64; ++i) {
    bool top = rem >> 63;
    rem <<= 1;
    q <<= 1;
    if (top || rem >= a.m) {
      rem -= a.m;
      q |= 1;
    }
  }
  return {q + (rem != 0), -a.e - 127};
}
// Exact image of a finite non-negative binary64.
RESIDUUM_HD Up up_from_bits(uint64_t bits) {
  Decoded d = decode(bits);
  return up_make(uint64_t(d.sm), d.e);
}
} // namespace residuum::arith
