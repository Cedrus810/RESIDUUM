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
  NearOverflow,
  Rare, // a few rows and columns meet only in elements 2^-phi times smaller, or in zeros
  Blocks, // two halves of the indices; a and b are 2^-phi times smaller between the halves
  Band // elements fall off as 2^-(distance from the diagonal / phi)^2, down to nothing
};
struct Pair {
  std::vector<double> a, b;
};
Pair generate(Family family, int m, int k, int n, uint64_t seed,
              double phi = 1);
} // namespace residuum::test
