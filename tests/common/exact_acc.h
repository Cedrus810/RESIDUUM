#pragma once
// Sum of nonnegative products |x y| of finite binary64 numbers, exactly: a fixed-point
// number in units of 2^-2148 that no sum of fewer than 2^32 products overflows.
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
namespace residuum::test {
class ExactAcc {
public:
  static constexpr int kLimbs = 67; // 2148 + 2048 + 32 < 67 * 64
  void clear() { std::memset(limb_, 0, sizeof limb_); }
  void add(double x, double y) {
    int ex, ey;
    const uint64_t mx = split(x, &ex), my = split(y, &ey);
    add((unsigned __int128)mx * my, ex + ey + 2148);
  }
  __float128 value() const { return to_float(limb_); }
  // |t - (pos - neg)| for finite t; the difference is exact, its conversion is not.
  static __float128 error(const ExactAcc &pos, const ExactAcc &neg, double t) {
    ExactAcc a = pos, b = neg;
    int e;
    const uint64_t m = split(t, &e);
    (std::signbit(t) ? a : b).add((unsigned __int128)m, e + 2148);
    int i = kLimbs - 1;
    while (i > 0 && a.limb_[i] == b.limb_[i])
      --i;
    if (a.limb_[i] < b.limb_[i])
      std::swap(a, b);
    uint64_t borrow = 0;
    for (int l = 0; l < kLimbs; ++l) {
      const unsigned __int128 d = (unsigned __int128)a.limb_[l] - b.limb_[l] - borrow;
      a.limb_[l] = uint64_t(d);
      borrow = uint64_t(d >> 64) & 1;
    }
    return a.value();
  }
  const uint64_t *limbs() const { return limb_; }

private:
  // |x| = result * 2^e
  static uint64_t split(double x, int *e) {
    const uint64_t b = std::bit_cast<uint64_t>(x), f = b & ((1ull << 52) - 1);
    const int exp = int(b >> 52) & 2047;
    *e = (exp ? exp : 1) - 1075;
    return exp ? f | 1ull << 52 : f;
  }
  void add(unsigned __int128 v, int shift) {
    int l = shift / 64;
    const int r = shift % 64;
    const uint64_t lo = uint64_t(v), hi = uint64_t(v >> 64);
    const uint64_t part[3] = {lo << r, r ? hi << r | lo >> (64 - r) : hi, r ? hi >> (64 - r) : 0};
    uint64_t carry = 0;
    for (int i = 0; l < kLimbs && (i < 3 || carry); ++i, ++l) {
      const unsigned __int128 s = (unsigned __int128)limb_[l] + (i < 3 ? part[i] : 0) + carry;
      limb_[l] = uint64_t(s);
      carry = uint64_t(s >> 64);
    }
  }
  static __float128 to_float(const uint64_t *x) {
    static const auto unit = [] { // of each limb
      std::array<__float128, kLimbs> u;
      u[0] = 1;
      for (int i = 0; i < 2148; ++i)
        u[0] /= 2;
      for (int l = 1; l < kLimbs; ++l)
        u[size_t(l)] = u[size_t(l - 1)] * 0x1p64;
      return u;
    }();
    __float128 r = 0;
    for (int l = 0; l < kLimbs; ++l)
      if (x[l])
        r += __float128(x[l]) * unit[size_t(l)];
    return r;
  }
  uint64_t limb_[kLimbs]{};
};
} // namespace residuum::test
