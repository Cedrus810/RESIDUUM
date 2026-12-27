#pragma once
// Sum of a few wide integers with different scales (ADR-0017), rounded to binary64 once at
// the end. Integer arithmetic only, so there is no underflow, overflow or double rounding on
// the way. Host and device share this code.
#include "arithmetic/rounding/binary64.h"
#include "arithmetic/rounding/epilogue.h"
namespace residuum::arith {
// value = (-1)^sign M 2^e. M has 96 bits, the leading one set, or everything is 0.
struct alignas(16) Partial {
  uint32_t m[3]; // little-endian
  uint32_t se;   // sign << 31 | (e + kPartialBias)
};
constexpr int32_t kPartialBias = 1 << 20;
// Both operations truncate. Their results are off by less than 2^-95 of the magnitude of the
// result, and partial_add by another 2^-126 of the larger operand. With g terms of magnitudes
// that add up to S the sum is off by less than (2 g + 1) 2^-95 S: below 2^-80 S for g < 2^13.
constexpr int kPartialError = -80;
RESIDUUM_HD Partial partial_make(uint64_t hi, uint32_t lo, bool neg, int32_t e) {
  return {{lo, uint32_t(hi), uint32_t(hi >> 32)}, uint32_t(neg) << 31 | uint32_t(e + kPartialBias)};
}
// (-1)^neg a 2^e for W little-endian 64-bit words. No index depends on the data: that would
// put the array on the stack in device memory.
template <int W>
RESIDUUM_HD Partial partial_from_words(const uint64_t (&a)[W], bool neg, int32_t e) {
  uint64_t w[W];
  for (int i = 0; i < W; ++i)
    w[i] = a[i];
  for (int step = 1; step < W; ++step)
    if (!w[W - 1]) {
      for (int i = W - 1; i; --i)
        w[i] = w[i - 1];
      w[0] = 0;
      e -= 64;
    }
  uint64_t hi = w[W - 1], lo = 0;
  if (!hi)
    return {};
  const int lead = 64 - width(hi);
  if constexpr (W > 1)
    lo = w[W - 2];
  if (lead) {
    hi = hi << lead | lo >> (64 - lead);
    lo <<= lead;
    if constexpr (W > 2)
      lo |= w[W - 3] >> (64 - lead);
  }
  return partial_make(hi, uint32_t(lo >> 32), neg, e + 64 * (W - 2) + 32 - lead);
}
template <int N>
RESIDUUM_HD Partial partial_from_limbs(const uint32_t (&a)[N], bool neg, int32_t e) {
  uint64_t w[(N + 1) / 2];
  for (int i = 0; i < (N + 1) / 2; ++i)
    w[i] = a[2 * i];
  for (int i = 0; 2 * i + 1 < N; ++i)
    w[i] |= uint64_t(a[2 * i + 1]) << 32;
  return partial_from_words(w, neg, e);
}
RESIDUUM_HD Partial partial_add(Partial x, Partial y) {
  if (!x.m[2])
    return y;
  if (!y.m[2])
    return x;
  using U = unsigned __int128;
  auto wide = [](const Partial &p) { // M 2^31: one bit of room above, 31 guard bits below
    return U(uint64_t(p.m[2]) << 32 | p.m[1]) << 63 | U(p.m[0]) << 31;
  };
  const int32_t ex = int32_t(x.se & INT32_MAX), ey = int32_t(y.se & INT32_MAX);
  U a = wide(x), b = wide(y);
  const bool swap = ex < ey || (ex == ey && a < b), differ = (x.se ^ y.se) >> 31;
  if (swap) {
    const U t = a;
    a = b;
    b = t;
  }
  const int32_t e = swap ? ey : ex, d = swap ? ey - ex : ex - ey;
  b = d >= 128 ? U(0) : b >> d;
  U z = differ ? a - b : a + b;
  if (!z)
    return {};
  const uint64_t top = uint64_t(z >> 64);
  const int lead = top ? 64 - width(top) : 128 - width(uint64_t(z));
  z <<= lead;
  return partial_make(uint64_t(z >> 64), uint32_t(uint64_t(z) >> 32), (swap ? y.se : x.se) >> 31,
                      e + 1 - lead - kPartialBias);
}
// One round-to-nearest-even.
RESIDUUM_HD uint64_t partial_pack(const Partial &p) {
  const uint64_t w[2] = {p.m[0] | uint64_t(p.m[1]) << 32, p.m[2]};
  return pack_words(w, p.se >> 31, int32_t(p.se & INT32_MAX) - kPartialBias);
}
// The CRT kernels add their result T_p to sum[i + j * ld] instead of writing C; the last of
// the terms goes to C with the rest.
struct PartialSum {
  Partial *sum;
  int64_t ld;
  bool first, last; // first: sum is not read. last: sum is not written, C is
};
RESIDUUM_HD void partial_store(const PartialSum &to, int64_t at, Partial term, const Epilogue &epi,
                               uint64_t *c) {
  if (!to.first)
    term = partial_add(to.sum[at], term);
  if (!to.last) {
    to.sum[at] = term;
    return;
  }
  const uint64_t t = partial_pack(term);
  *c = epi.mode == 0   ? epilogue_apply<0>(epi, t, 0)
       : epi.mode == 1 ? epilogue_apply<1>(epi, t, 0)
                       : epilogue_apply<2>(epi, t, *c);
}
} // namespace residuum::arith
