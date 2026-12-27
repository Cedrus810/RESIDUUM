#include "arithmetic/rounding/binary64.h"
#include "common/check.h"
#include <algorithm>
#include <utility>
using namespace residuum::arith;
int main() {
  CHECK(classify(0) == FpClass::Zero && classify(1) == FpClass::Subnormal &&
        classify(hidden) == FpClass::Normal);
  CHECK(classify(2047ull << 52) == FpClass::Inf &&
        classify(UINT64_MAX) == FpClass::NaN);
  std::mt19937_64 rng(181);
  for (int i = 0; i < 210000; ++i) {
    uint64_t b = rng();
    if (i < 100000)
      b &= (1ull << 63) | (hidden - 1);
    if (classify(b) >= FpClass::Inf)
      continue;
    auto [m, e] = decode(b);
    auto v = uint64_t(m < 0 ? -m : m);
    uint32_t x[] = {uint32_t(v), uint32_t(v >> 32)};
    CHECK(pack_rne(x, 2, m < 0, e) == (v ? b : 0));
  }
  std::ifstream f("pack_rne.txt");
  std::string header;
  getline(f, header);
  int neg, n, count = 0;
  auto emin = mpfr_get_emin(), emax = mpfr_get_emax();
  mpfr_t val;
  mpfr_init2(val, 53);
  CHECK(!mpfr_set_emin(-1073) && !mpfr_set_emax(1024));
  while (f >> std::hex >> neg >> n) {
    CHECK(n >= 1 && n <= 8);
    uint32_t x[8]{};
    for (int i = 0; i < n; ++i)
      CHECK(f >> x[i]);
    int e;
    uint64_t want;
    CHECK(f >> e >> want);
    CHECK(pack_rne(x, n, neg, e) == want);
    CHECK(pack_limbs(x, neg, e) == want);
    [&]<int... I>(std::integer_sequence<int, I...>) { // the narrowest array that holds it
      ((n == I + 1 ? [&] {
        uint32_t y[I + 1];
        std::copy(x, x + I + 1, y);
        CHECK(pack_limbs(y, neg, e) == want);
      }() : void()), ...);
    }(std::make_integer_sequence<int, 8>{});
    auto z = integer(x, n, neg);
    int inex = mpfr_set_z_2exp(val, z.get_mpz_t(), e, MPFR_RNDN);
    mpfr_subnormalize(val, inex, MPFR_RNDN);
    CHECK(std::bit_cast<uint64_t>(mpfr_get_d(val, MPFR_RNDN)) == want);
    ++count;
  }
  mpfr_set_emin(emin);
  mpfr_set_emax(emax);
  mpfr_clear(val);
  CHECK(count == 44057);
  // Every width and exponent, long runs of zeros and ones around the rounding bit.
  for (int i = 0; i < 2000000; ++i) {
    uint32_t x[8]{};
    const int n = 1 + int(rng() % 256), cut = int(rng() % 256);
    for (int b = 0; b < n; ++b) {
      const bool set = b == n - 1 || (b > cut ? rng() & 1 : i & 1);
      x[b / 32] |= uint32_t(set) << (b % 32);
    }
    if (i % 3 == 0)
      x[rng() % 8] ^= 1u << (rng() % 32);
    const int e = (i % 2 ? int(rng() % 2500) - 1300 : i % 4 ? -1074 - n + int(rng() % 60) - 3
                                                          : 1024 - n + int(rng() % 5) - 2);
    CHECK(pack_limbs(x, i & 2, e) == pack_rne(x, 8, i & 2, e));
  }
}
