#include "arithmetic/quantize/quantize.h"
#include "arithmetic/rns/moduli.h"
#include "arithmetic/rns/residue.h"
#include "common/check.h"
#include <algorithm>
using namespace residuum::arith;
int main() {
  std::ifstream f("quantize.txt");
  std::mt19937 rng(181);
  int q, n, a, count = 0;
  bool exact;
  while (f >> q >> n >> a >> exact) {
    std::vector<uint64_t> bits(n);
    VecStats s{};
    for (auto &b : bits) {
      CHECK(f >> b);
      stats_accumulate(s, b);
    }
    bool lossless;
    CHECK(scale_exponent(s, q, &lossless) == a && exact == lossless);
    for (int k : {2, 3, 7}) {
      std::vector<VecStats> parts(k);
      for (auto b : bits)
        stats_accumulate(parts[rng() % k], b);
      std::shuffle(parts.begin(), parts.end(), rng);
      VecStats r{};
      for (auto p : parts)
        r = stats_merge(r, p);
      CHECK(r.emax == s.emax && r.lsb_min == s.lsb_min &&
            r.all_zero == s.all_zero);
    }
    for (auto b : bits) {
      mpz_class want;
      CHECK(f >> want);
      uint32_t x[4];
      bool neg = quantize_one(b, a, x, 4);
      CHECK(integer(x, 4, neg) == want && neg == (want < 0));
      mpq_class err = scaled(want, a) - mpq_class(std::bit_cast<double>(b));
      CHECK(abs(err) <= scaled(1, a - 1) && (!exact || err == 0));
    }
    ++count;
  }
  CHECK(count == 433);
  // The kernels' versions against the specification: all shifts, all bases.
  std::vector<Moduli> mods;
  for (int s = 2; s <= 24; ++s)
    mods.push_back(make_moduli(*find_basis(s)));
  std::mt19937_64 wide(182);
  for (int i = 0; i < 400000; ++i) {
    uint64_t b = wide();
    if (i % 8 == 0)
      b &= ~(2047ull << 52); // subnormal or zero
    if (i % 5 == 0)
      b &= ~0ull << (wide() % 53); // ties
    if (classify(b) >= FpClass::Inf)
      continue;
    const int shift = decode(b).e + int(wide() % 190) - 130; // up to 130 bits left, 59 right
    uint32_t x[4], y[4];
    const bool neg = quantize_one(b, shift, x, 4);
    CHECK(quantize_wide(b, shift, y) == neg && std::equal(x, x + 4, y));
    const Moduli &m = mods[wide() % mods.size()];
    for (int l = 0; l < m.s; ++l)
      CHECK(centered_residue(x, neg, m, l) == residue_centered(x, 4, neg, m.p[l]));
  }
  for (const Moduli &m : mods) { // all digits maximal
    const uint32_t x[4] = {~0u, ~0u, ~0u, ~0u};
    for (int l = 0; l < m.s; ++l)
      CHECK(centered_residue(x, true, m, l) == residue_centered(x, 4, true, m.p[l]));
  }
}
