#pragma once
#include <cstdint>
#include <vector>
namespace residuum::test {
enum class Family {
  Uniform,
  Hpl,
  Phi,
  Scaled,
  Cancel,
  Sparse,
  Normal,
  RankDef,
  Tie,
  Zero,
  MinNormal,
  Subnormal,
  NearOverflow
};
struct Pair {
  std::vector<double> a, b;
};
Pair generate(Family family, int m, int k, int n, uint64_t seed,
              double phi = 1);
} // namespace residuum::test
