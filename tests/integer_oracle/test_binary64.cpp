#include "arithmetic/rounding/binary64.h"
#include "common/check.h"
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
}
