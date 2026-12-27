#pragma once
// 256-bit two's complement accumulator for exact dense sums plus binary64
// products (ADR-0012). Host and device share this code.
#include "arithmetic/crt/partial.h"
#include "arithmetic/rounding/binary64.h"
namespace residuum::arith {
struct Acc256 {
  uint64_t w[4]; // little-endian
};
RESIDUUM_HD uint64_t mul_high(uint64_t a, uint64_t b) {
#ifdef __CUDA_ARCH__
  return __umul64hi(a, b);
#else
  return uint64_t((static_cast<unsigned __int128>(a) * b) >> 64);
#endif
}
// acc += neg ? -v : v for a 256-bit magnitude v.
RESIDUUM_HD void acc_add(Acc256 &acc, const uint64_t *v, bool neg) {
  const uint64_t flip = neg ? ~0ull : 0;
#ifdef __CUDA_ARCH__
  // flip + neg carries exactly if neg
  asm("{ .reg .u64 t;\n\tadd.cc.u64 t, %8, %9;\n\taddc.cc.u64 %0, %0, %4;\n\taddc.cc.u64 %1, %1, %5;\n\t"
      "addc.cc.u64 %2, %2, %6;\n\taddc.u64 %3, %3, %7; }"
      : "+l"(acc.w[0]), "+l"(acc.w[1]), "+l"(acc.w[2]), "+l"(acc.w[3])
      : "l"(v[0] ^ flip), "l"(v[1] ^ flip), "l"(v[2] ^ flip), "l"(v[3] ^ flip), "l"(flip),
        "l"(uint64_t(neg)));
#else
  uint64_t carry = neg;
  for (int i = 0; i < 4; ++i) { // -v = ~v + 1
    const uint64_t x = (v[i] ^ flip) + carry;
    const uint64_t c1 = x < carry;
    acc.w[i] += x;
    carry = c1 + (acc.w[i] < x);
  }
#endif
}
// Exponent of the leading bit; x must be nonzero and finite.
RESIDUUM_HD int32_t top_exponent(uint64_t bits) {
  const int e = int(bits >> 52) & 2047;
  if (e)
    return e - 1023;
  return width(bits & (hidden - 1)) - 1075;
}
// acc += trunc(x * y * 2^-unit). The caller guarantees that the product stays
// below 2^254 units; its error is below one unit.
RESIDUUM_HD void acc_add_product(Acc256 &acc, uint64_t x, uint64_t y,
                                 int32_t unit) {
  const Decoded a = decode(x), b = decode(y);
  if (!a.sm || !b.sm)
    return;
  const bool neg = (a.sm < 0) != (b.sm < 0);
  const uint64_t ma = a.sm < 0 ? -a.sm : a.sm, mb = b.sm < 0 ? -b.sm : b.sm;
  uint64_t lo = ma * mb, hi = mul_high(ma, mb);
  int sh = a.e + b.e - unit;
  if (sh < 0) {
    sh = -sh;
    if (sh >= 128)
      return;
    if (sh >= 64) {
      lo = hi >> (sh - 64);
      hi = 0;
    } else {
      lo = (lo >> sh) | (hi << (64 - sh));
      hi >>= sh;
    }
    sh = 0;
  }
  const int word = sh >> 6, bit = sh & 63;
  const uint64_t p0 = lo << bit, p1 = (hi << bit) | (bit ? lo >> (64 - bit) : 0),
                 p2 = bit ? hi >> (64 - bit) : 0;
  uint64_t v[4];
  for (int i = 0; i < 4; ++i)
    v[i] = i == word ? p0 : i == word + 1 ? p1 : i == word + 2 ? p2 : 0;
  acc_add(acc, v, neg);
}
// One round-to-nearest-even of acc * 2^unit.
RESIDUUM_HD uint64_t acc_pack(const Acc256 &acc, int32_t unit) {
  const bool neg = acc.w[3] >> 63;
  Acc256 mag{};
  acc_add(mag, acc.w, neg);
  return pack_words(mag.w, neg, unit);
}
// acc * 2^unit as a term of a sum.
RESIDUUM_HD Partial acc_partial(const Acc256 &acc, int32_t unit) {
  const bool neg = acc.w[3] >> 63;
  Acc256 mag{};
  acc_add(mag, acc.w, neg);
  return partial_from_words(mag.w, neg, unit);
}
} // namespace residuum::arith
