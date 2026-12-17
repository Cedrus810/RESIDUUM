#pragma once
#include "arithmetic/common/hd.h"
namespace residuum::arith {
enum class FpClass : uint8_t { Zero, Subnormal, Normal, Inf, NaN };
struct Decoded {
  int64_t sm;
  int32_t e;
};
constexpr uint64_t hidden = 1ull << 52;
RESIDUUM_HD FpClass classify(uint64_t bits) {
  unsigned exp = (bits >> 52) & 2047;
  bool frac = bits & (hidden - 1);
  if (exp == 2047)
    return frac ? FpClass::NaN : FpClass::Inf;
  if (!exp)
    return frac ? FpClass::Subnormal : FpClass::Zero;
  return FpClass::Normal;
}
// Caller excludes nonfinite values.
RESIDUUM_HD Decoded decode(uint64_t bits) {
  int exp = (bits >> 52) & 2047;
  int64_t m = (bits & (hidden - 1)) | (exp ? hidden : 0);
  return {bits >> 63 ? -m : m, exp ? exp - 1075 : (m ? -1074 : 0)};
}
RESIDUUM_HD int width(uint64_t v) {
  int n = 0;
  while (v) {
    ++n;
    v >>= 1;
  }
  return n;
}
RESIDUUM_HD int bit_length(const uint32_t *a, int n) {
  while (n && !a[n - 1])
    --n;
  return n ? 32 * (n - 1) + width(a[n - 1]) : 0;
}
// Read a 32-bit window starting at an arbitrary bit offset, zero extended.
RESIDUUM_HD uint32_t window(const uint32_t *a, int n, int offset) {
  if (offset <= -32 || offset >= 32 * n)
    return 0;
  if (offset < 0)
    return a[0] << (-offset);
  int i = offset / 32, b = offset % 32;
  uint32_t r = a[i] >> b;
  if (b && i + 1 < n)
    r |= a[i + 1] << (32 - b);
  return r;
}
RESIDUUM_HD uint64_t pack_rne(const uint32_t *a, int n, bool neg, int32_t e) {
  int bits = bit_length(a, n);
  if (!bits)
    return 0;
  uint64_t sign = uint64_t(neg) << 63, inf = 2047ull << 52;
  int top = bits - 1 + e;
  if (top > 1023)
    return sign | inf;
  if (top < -1075)
    return sign;
  int t = top - 52 < -1074 ? -1074 : top - 52;
  int shift = t - e;
  uint64_t q = window(a, n, shift) | (uint64_t(window(a, n, shift + 32)) << 32);
  if (shift > 0 && (window(a, n, shift - 1) & 1)) {
    bool sticky = false;
    for (int i = 0; i < shift - 1; i += 32) {
      int b = shift - 1 - i;
      sticky |= (a[i / 32] & (b >= 32 ? UINT32_MAX : ((1u << b) - 1))) != 0;
    }
    q += sticky || (q & 1);
  }
  // Adding the implicit bit carries into the exponent even at the normal
  // boundary.
  return sign | ((uint64_t(t + 1074) << 52) + q);
}
} // namespace residuum::arith
