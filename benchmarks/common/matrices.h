#pragma once
// Random n x n column-major test matrices, filled by 20 host threads. One seed per
// column, so the data does not depend on the number of threads.
#include <cmath>
#include <cstdint>
#include <random>
#include <thread>
#include <vector>
constexpr const char *kDist[] = {"uniform", "normal", "phi=2", "phi=4"};
inline void fill(std::vector<double> &x, int64_t n, int dist, int seed) {
  std::vector<std::thread> pool;
  for (int w = 0; w < 20; ++w)
    pool.emplace_back([&, w] {
      for (int64_t j = w; j < n; j += 20) {
        std::mt19937_64 rng(uint64_t(seed) * 1000003 + uint64_t(j));
        std::uniform_real_distribution<double> u(-1, 1);
        std::normal_distribution<double> g;
        for (int64_t i = 0; i < n; ++i)
          x[size_t(j * n + i)] =
              dist == 0   ? u(rng)
              : dist == 1 ? g(rng)
                          : u(rng) * .5 * std::exp((dist == 2 ? 2 : 4) * g(rng));
      }
    });
  for (auto &t : pool)
    t.join();
}
