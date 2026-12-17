// Dependency-free regression cases with analytically known answers.
#include "arithmetic/reference/gemm_ref.h"
#include <array>
#include <bit>
#include <cstdio>
#include <limits>

using namespace residuum::arith;

int main() {
  constexpr auto nan = std::numeric_limits<double>::quiet_NaN();
  constexpr uint64_t untouched = 0xdeadbeefdeadbeefULL;
  // Columns of A are (3, -2), (1, 1). The third row is padding.
  const double a[] = {3, -2, nan, 1, 1, nan};
  double b[] = {1, 2, nan, -2, 3, nan};
  constexpr std::array<uint64_t, 6> expected = {
      std::bit_cast<uint64_t>(5.), 0, untouched,
      std::bit_cast<uint64_t>(-3.), std::bit_cast<uint64_t>(7.), untouched};
  for (int s = 2; s <= residuum::basis::kMaxModuli; ++s) {
    const auto *table = find_basis(s);
    std::array<uint64_t, 6> result;
    result.fill(untouched);
    if (!table || gemm_ref(*table, 2, 2, 2, a, 3, b, 3, result.data(), 3) !=
                      RefStatus::Ok ||
        result != expected) {
      std::fprintf(stderr, "exact product or padding mismatch at s=%d\n", s);
      return 1;
    }
    // A rejected second call must preserve the entire previous result.
    b[4] = nan;
    const auto status = gemm_ref(*table, 2, 2, 2, a, 3, b, 3, result.data(), 3);
    b[4] = 3;
    if (status != RefStatus::NonFinite || result != expected) {
      std::fprintf(stderr, "rejection changed output at s=%d\n", s);
      return 1;
    }
  }
}
