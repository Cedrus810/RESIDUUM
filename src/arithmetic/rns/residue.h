#pragma once
#include "arithmetic/common/hd.h"
namespace residuum::arith {
RESIDUUM_HD uint32_t reduce_acc(int32_t acc, uint32_t p) {
  int r = acc % int(p);
  return r < 0 ? r + int(p) : r;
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
