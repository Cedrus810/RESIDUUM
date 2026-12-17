#include "generators.h"
#include <cmath>
#include <random>
#include <stdexcept>
namespace residuum::test {
Pair generate(Family family, int m, int k, int n, uint64_t seed, double phi) {
  if (m < 1 || n < 1 || k < 1 || (family == Family::Cancel && k % 2) ||
      (family == Family::Tie && k < 2))
    throw std::invalid_argument("shape");
  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<double> uniform(-1, 1);
  std::normal_distribution<double> normal;
  Pair d;
  auto fill = [&](auto &data, int rows, int cols, bool left) {
    data.resize(size_t(rows) * cols);
    for (int i = 0; i < rows; ++i) {
      int scale = std::uniform_int_distribution<int>(-40, 40)(rng);
      for (int j = 0; j < cols; ++j) {
        double x = uniform(rng);
        switch (family) {
        case Family::Hpl:
          x /= 2;
          break;
        case Family::Phi:
          x *= 0.5 * std::exp(phi * normal(rng));
          break;
        case Family::Scaled:
          x = std::ldexp(x, scale);
          break;
        case Family::Sparse:
          if (uniform(rng) > -0.8)
            x = 0;
          break;
        case Family::Normal:
          x = normal(rng);
          break;
        case Family::Zero:
          if (left ? i == 0 : j == 0)
            x = left ? 0. : -0.;
          break;
        case Family::MinNormal:
          x = left ? 0x1p-1022 : 1;
          break;
        case Family::Subnormal:
          if (left)
            x = std::ldexp(x, -1040);
          break;
        case Family::NearOverflow:
          x = std::ldexp(x, left ? 600 : 420);
          break;
        case Family::Tie:
          x = left ? (j == 0 ? 1. : j == 1 ? 0x1p-53 : 0.) : 1.;
          break;
        default:
          break;
        }
        data[size_t(j) * rows + i] = x;
      }
    }
  };
  fill(d.a, m, k, true);
  fill(d.b, k, n, false);
  if (family == Family::Cancel) {
    for (size_t i = 0; i < d.a.size() / 2; ++i)
      d.a[i + d.a.size() / 2] = d.a[i];
    for (int j = 0; j < n; ++j)
      for (int h = 0; h < k / 2; ++h) {
        size_t i = size_t(j) * k + h;
        d.b[i + k / 2] =
            -d.b[i] *
            (1 + std::uniform_int_distribution<int>(-4, 4)(rng) * 0x1p-50);
      }
  }
  if (family == Family::RankDef)
    for (int h = 0; h < k; ++h)
      for (int i = 1; i < m; ++i)
        d.a[size_t(h) * m + i] = d.a[size_t(h) * m];
  return d;
}
} // namespace residuum::test
