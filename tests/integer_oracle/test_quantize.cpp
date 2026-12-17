#include "arithmetic/quantize/quantize.h"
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
}
