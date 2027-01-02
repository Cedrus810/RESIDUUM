#pragma once
#include "arithmetic/common/hd.h"
namespace residuum::arith {
RESIDUUM_HD uint32_t reduce_acc(int32_t acc, uint32_t p) {
  int r = acc % int(p);
  return r < 0 ? r + int(p) : r;
}
// Exact same value as reduce_acc(acc, p) for p in [3, 255], using precomputed
// inv = floor(2^32 / p) and off = (2^31) % p.
RESIDUUM_HD uint32_t reduce_acc_fast(int32_t acc, uint32_t p, uint32_t inv, uint32_t off) {
  const uint32_t u = uint32_t(acc) ^ 0x80000000u;
#ifdef __CUDA_ARCH__
  const uint32_t q = __umulhi(u, inv);
#else
  const uint32_t q = uint32_t((uint64_t(u) * inv) >> 32);
#endif
  uint32_t r = u - q * p;
  if (r >= p)
    r -= p;
  const int32_t d = int32_t(r) - int32_t(off);
  return d < 0 ? uint32_t(d + int32_t(p)) : uint32_t(d);
}
RESIDUUM_HD uint32_t addmod(uint32_t a, uint32_t b, uint32_t p) {
  return a + b >= p ? a + b - p : a + b;
}
RESIDUUM_HD int8_t residue_centered(const uint32_t *limbs, int n, bool neg,
                                    uint32_t p) {
  uint64_t r = 0;
  while (n)
    r = ((r << 32) | limbs[--n]) % p;
  int v = r > p / 2 ? int(r) - int(p) : int(r);
  return int8_t(neg ? -v : v);
}
} // namespace residuum::arith
