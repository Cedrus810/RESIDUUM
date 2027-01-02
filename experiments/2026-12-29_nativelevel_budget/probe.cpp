// CPU feasibility probe for dense square inputs only. Column RNG as in
// benchmarks/common/matrices.h. Keep just the sampled vectors.
#include "arithmetic/bounds/plan_bits.h"
#include "dispatcher/planner/planner.h"
#include <array>
#include <cstdio>
#include <cstdlib>
#include <random>
using namespace residuum;
using namespace residuum::dispatch;
constexpr int S = kSamples;
struct Side {
  std::vector<double> square;
  double norm[S]{}, top[S]{};
  Side(int n, int dist, int seed, bool rows) : square(S * n) {
    for (int j = 0; j < (rows ? n : S); ++j) {
      int col = rows ? j : sample_vector(n, j);
      std::mt19937_64 rng(uint64_t(seed) * 1000003 + col);
      std::uniform_real_distribution<double> u(-1, 1);
      std::normal_distribution<double> g;
      int v = 0;
      for (int i = 0; i < n; ++i) {
        double x = dist == 0 ? u(rng)
                   : dist == 1
                       ? g(rng)
                       : u(rng) * .5 * std::exp((dist == 2 ? 2 : 4) * g(rng));
        if (rows && (v == S || i != sample_vector(n, v)))
          continue;
        int r = rows ? v++ : j;
        square[r * n + (rows ? j : i)] = x * x;
        norm[r] += x * x;
        top[r] = std::max(top[r], std::abs(x));
      }
    }
    for (int i = 0; i < S; i++)
      top[i] = std::ldexp(1., std::ilogb(top[i]));
  }
};
int main() {
  puts("seed_offset,n,dist,old_s,qa,qb,replay_ratio,cs_s,cs_ratio,prev_ratio,"
       "tile_mean,tile_min,tile_max");
  int seed, n, d, s0, qa, qb;
  while (scanf("%d%d%d%d%d%d", &seed, &n, &d, &s0, &qa, &qb) == 6) {
    Side a(n, d, 2 * d + 1 + seed, true), b(n, d, 2 * d + 2 + seed, false);
    double inv[S][S], na = 0, nb = 0;
    for (int i = 0; i < S; i++)
      for (int j = 0; j < S; j++) {
        double t = 0;
        for (int h = 0; h < n; h++)
          t += a.square[i * n + h] * b.square[j * n + h];
        inv[i][j] = 1. / (n * t);
        na = std::max(na, a.top[i] * a.top[i] * b.norm[j] * inv[i][j]);
        nb = std::max(nb, b.top[j] * b.top[j] * a.norm[i] * inv[i][j]);
      }
    const double replay =
        (std::ldexp(na, -2 * qa) + std::ldexp(nb, -2 * qb)) * 0x1p107;
    int first[16]{}, cs = 0;
    double score = 0, prev = 0;
    for (int s = 10; s <= 24; s++) {
      auto &t = *arith::find_basis(s);
      double p = 1;
      for (int l = 0; l < s; l++)
        p *= t.moduli[l];
      double R = .999 * std::sqrt(p / 2) - .5 * std::sqrt(n);
      // Error amplitude is half a quantization step. Same conservative
      // separate maxima as NativeLevel, with the CS step per vector.
      auto amp2 = [&](double norm) {
        return std::exp2(2 * (std::ceil(std::log2(std::sqrt(norm) / R)) - 1));
      };
      double x[16]{}, y[16]{};
      for (int i = 0; i < S; i++)
        for (int j = 0; j < S; j++) {
          int z = 4 * (i / (S / 4)) + j / (S / 4);
          x[z] = std::max(x[z], amp2(a.norm[i]) * b.norm[j] * inv[i][j]);
          y[z] = std::max(y[z], amp2(b.norm[j]) * a.norm[i] * inv[i][j]);
        }
      for (int z = 0; z < 16; z++)
        if (!first[z] && (x[z] + y[z]) * 0x1p107 <= 1)
          first[z] = s;
      prev = score;
      score = (*std::max_element(x, x + 16) + *std::max_element(y, y + 16)) *
              0x1p107;
      if (score <= 1) {
        cs = s;
        break;
      }
    }
    if (!cs || !*std::min_element(first, first + 16))
      return 2;
    int sum = 0;
    for (int z : first)
      sum += z;
    printf("%d,%d,%d,%d,%d,%d,%.8g,%d,%.8g,%.8g,%.4f,%d,%d\n", seed, n, d, s0,
           qa, qb, replay, cs, score, prev, sum / 16.,
           *std::min_element(first, first + 16),
           *std::max_element(first, first + 16));
    fflush(stdout);
  }
}
