// tests/common/exact_acc.h against GMP: random binary64 of every exponent.
#include "common/check.h"
#include "common/exact_acc.h"
#include <random>
using residuum::test::ExactAcc;
static mpz_class units(double x) { // of 2^-1074
  mpq_class q = scaled(mpq_class(x), 1074);
  return q.get_num();
}
static mpz_class integer(const ExactAcc &a) {
  mpz_class z;
  mpz_import(z.get_mpz_t(), ExactAcc::kLimbs, -1, 8, 0, 0, a.limbs());
  return z;
}
int main() {
  std::mt19937_64 rng(23);
  for (int round = 0; round < 2000; ++round) {
    ExactAcc pos, neg;
    mpz_class p = 0, n = 0;
    const int spread = round % 3 == 0 ? 2046 : round % 3 == 1 ? 60 : 1;
    const int base = int(rng() % uint64_t(2047 - spread));
    auto draw = [&] {
      const uint64_t e = uint64_t(base) + rng() % uint64_t(spread);
      return std::bit_cast<double>((rng() & 0x800fffffffffffffull) | e << 52);
    };
    for (int h = 0; h < 200; ++h) {
      const double x = draw(), y = h % 50 ? draw() : 0.;
      const mpz_class v = units(x) * units(y);
      if (std::signbit(x) != std::signbit(y))
        neg.add(x, y), n -= v;
      else
        pos.add(x, y), p += v;
    }
    CHECK(integer(pos) == p && integer(neg) == n);
    // The difference is exact and its conversion to 113 bits is within 2^-111.
    const double t = round % 2 ? draw() : 0.;
    const mpz_class want = abs(units(t) * (mpz_class(1) << 1074) - (p - n));
    const __float128 got = ExactAcc::error(pos, neg, t); // in units of 1
    if (got == 0) {
      CHECK(want == 0);
      continue;
    }
    const auto bits = std::bit_cast<unsigned __int128>(got);
    const uint64_t half[2] = {uint64_t(bits), (uint64_t(bits >> 64) & 0xffffffffffffull) | 1ull << 48};
    const int e = int(bits >> 112) - 16383 - 112 + 2148;
    mpz_class back;
    mpz_import(back.get_mpz_t(), 2, -1, 8, 0, 0, half);
    back = e >= 0 ? mpz_class(back << e) : mpz_class(back >> -e);
    const mpz_class off = abs(back - want);
    CHECK((off << 111) <= want);
  }
}
