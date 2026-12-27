// arithmetic/crt/partial.h against GMP: sums of terms with scales far apart, with
// cancellation, and the one rounding at the end, subnormal and overflowing results included.
#include "arithmetic/crt/partial.h"
#include "arithmetic/crt/accumulate.h"
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <gmpxx.h>
#include <random>
using namespace residuum::arith;
#define CHECK(x)                                                                                   \
  do {                                                                                             \
    if (!(x)) {                                                                                    \
      std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #x);                                      \
      std::exit(1);                                                                                \
    }                                                                                              \
  } while (0)
constexpr int kUnit = 6000; // mpz values are in units of 2^-kUnit
static mpz_class value(const Partial &p) {
  if (!p.m[2])
    return 0;
  CHECK(p.m[2] >> 31);
  mpz_class v = p.m[2];
  v = (v << 32) + p.m[1];
  v = (v << 32) + p.m[0];
  v <<= unsigned(int32_t(p.se & INT32_MAX) - kPartialBias + kUnit);
  return p.se >> 31 ? mpz_class(-v) : v;
}
template <int N> static void sums(std::mt19937_64 &rng, int cases) {
  auto pick = [&](int lo, int hi) { return std::uniform_int_distribution<int>(lo, hi)(rng); };
  for (int c = 0; c < cases; ++c) {
    const int terms = pick(1, 64), spread = pick(0, 1) ? pick(0, 40) : pick(0, 1500);
    const int middle = pick(-1100, 400);
    mpz_class exact = 0, magnitude = 0;
    Partial sum{};
    uint32_t last[N]{};
    int e = 0;
    bool neg = false;
    for (int t = 0; t < terms; ++t) {
      if (t && !pick(0, 5)) {
        neg = !neg; // the same again with the other sign, sometimes one unit off
        last[0] ^= uint32_t(pick(0, 1));
      } else {
        const int bits = pick(0, 32 * N);
        for (int i = 0; i < N; ++i) {
          last[i] = pick(0, 3) ? uint32_t(rng()) : pick(0, 1) ? 0u : ~0u;
          last[i] = bits >= 32 * (i + 1) ? last[i] : bits <= 32 * i ? 0 : last[i] & ((1u << (bits - 32 * i)) - 1);
        }
        e = middle - pick(0, spread), neg = pick(0, 1);
      }
      mpz_class z = 0;
      for (int i = N - 1; i >= 0; --i)
        z = (z << 32) + last[i];
      z <<= unsigned(e + kUnit);
      magnitude += z;
      exact += neg ? mpz_class(-z) : z;
      const Partial term = partial_from_limbs(last, neg, e);
      CHECK(abs(value(term) - (neg ? mpz_class(-z) : z)) << 95 <= z);
      if constexpr (N == 7) { // through the accumulator of the outlier kernel
        uint64_t w[4]{};
        for (int i = 0; i < N; ++i)
          w[i / 2] |= uint64_t(last[i]) << (32 * (i % 2));
        Acc256 acc{};
        acc_add(acc, w, neg);
        const Partial same = acc_partial(acc, e);
        CHECK(same.se == term.se || !term.m[2]);
        CHECK(same.m[0] == term.m[0] && same.m[1] == term.m[1] && same.m[2] == term.m[2]);
      }
      sum = partial_add(sum, term);
    }
    const mpz_class error = abs(value(sum) - exact);
    CHECK(error << unsigned(-kPartialError) <= magnitude);
    // Rounding once: what pack_rne makes of the same 96 bits.
    const uint32_t m[3] = {sum.m[0], sum.m[1], sum.m[2]};
    CHECK(partial_pack(sum) == pack_rne(m, 3, sum.se >> 31, int32_t(sum.se & INT32_MAX) - kPartialBias));
  }
}
int main() {
  std::mt19937_64 rng(17);
  sums<1>(rng, 20000), sums<2>(rng, 20000), sums<3>(rng, 20000), sums<4>(rng, 20000);
  sums<5>(rng, 20000), sums<6>(rng, 20000), sums<7>(rng, 20000);
  // Order of the last addition, exact cancellation, a term far below the other one.
  const uint32_t one[1] = {1};
  const Partial x = partial_from_limbs(one, false, 0), y = partial_from_limbs(one, true, 0),
                tiny = partial_from_limbs(one, true, -5000);
  CHECK(!partial_add(x, y).m[2] && !partial_pack(partial_add(x, y)));
  CHECK(std::bit_cast<double>(partial_pack(partial_add(x, tiny))) == 1.0);
  CHECK(std::bit_cast<double>(partial_pack(partial_from_limbs(one, true, -1074))) == -0x1p-1074);
  std::printf("PASS partial sums, 140000 sums of up to 64 terms\n");
}
