#pragma once
// Slow host reference of the outlier path (ADR-0012), from the specification
// headers only: dense integers X, Y summed exactly, outlier products added.
#include "arithmetic/quantize/quantize.h"
#include "dispatcher/features/stats.h"
#include <vector>
namespace residuum::test {
// Column-major op(A) (m x k), op(B) (k x n); returns T, m x n.
inline std::vector<uint64_t> split_reference(int64_t m, int64_t n, int64_t k,
                                             const uint64_t *A, const uint64_t *B,
                                             int t, int qa, int qb) {
  using namespace arith;
  using namespace dispatch;
  std::vector<VecNorm> na, nb;
  SideStats side;
  side_stats_host(0, m, k, A, m, &na);
  side_stats_host(1, k, n, B, k, &nb);
  split_host(0, m, k, A, m, t, na, &side);
  split_host(1, k, n, B, k, t, nb, &side);
  auto scale = [](const VecNorm &v, int q) { return v.nonzero ? v.emax + 1 - q : 0; };
  auto outlier = [](uint64_t x, const VecNorm &v) {
    return (x << 1) && top_exponent(x) > v.emax;
  };
  std::vector<uint64_t> T(size_t(m * n));
  for (int64_t j = 0; j < n; ++j)
    for (int64_t i = 0; i < m; ++i) {
      const VecNorm &u = na[size_t(i)], &v = nb[size_t(j)];
      const int a = scale(u, qa), b = scale(v, qb);
      Acc256 acc{};
      for (int64_t h = 0; h < k; ++h) {
        const uint64_t x = A[i + h * m], y = B[h + j * k];
        if (outlier(x, u) || outlier(y, v)) {
          acc_add_product(acc, x, y, a + b);
          continue;
        }
        uint32_t p[4], q[4];
        const bool neg = quantize_one(x, a, p, 4) != quantize_one(y, b, q, 4);
        uint32_t w[8]{};
        for (int r = 0; r < 4; ++r) {
          uint64_t carry = 0;
          for (int c = 0; c < 4; ++c) {
            carry += uint64_t(p[r]) * q[c] + w[r + c];
            w[r + c] = uint32_t(carry);
            carry >>= 32;
          }
          w[r + 4] = uint32_t(carry);
        }
        uint64_t wide[4];
        for (int c = 0; c < 4; ++c)
          wide[c] = w[2 * c] | uint64_t(w[2 * c + 1]) << 32;
        acc_add(acc, wide, neg);
      }
      T[size_t(j * m + i)] = acc_pack(acc, a + b);
    }
  return T;
}
} // namespace residuum::test
