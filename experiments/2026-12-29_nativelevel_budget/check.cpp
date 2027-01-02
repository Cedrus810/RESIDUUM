// Model quantization in binary64 for the dense random cases in probe.csv.
// Evaluate the benchmark's 16384 positions with binary128 reference sums.
#include "arithmetic/rns/basis.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
using namespace residuum;
using Vec = std::vector<double>;
constexpr int M = 16384;
Vec matrix(int n, int d, int seed, bool transpose) {
  Vec a(size_t(n) * n);
#pragma omp parallel for
  for (int j = 0; j < n; j++) {
    std::mt19937_64 rng(uint64_t(seed) * 1000003 + j);
    std::uniform_real_distribution<double> u(-1, 1);
    std::normal_distribution<double> g;
    for (int i = 0; i < n; i++) {
      double x = d == 0   ? u(rng)
                 : d == 1 ? g(rng)
                          : u(rng) * .5 * std::exp((d == 2 ? 2 : 4) * g(rng));
      a[transpose ? i * n + j : j * n + i] = x;
    }
  }
  return a;
}
Vec steps(const Vec &x, int n, double R) {
  Vec q(n);
  for (int i = 0; i < n; i++) {
    double s = 0;
    for (int h = 0; h < n; h++)
      s += x[i * n + h] * x[i * n + h];
    q[i] = std::exp2(std::ceil(std::log2(std::sqrt(s) / R)));
  }
  return q;
}
int main() {
  int n, d, s;
  puts("n,dist,cs_s,max_u,rms_u");
  while (scanf("%d%d%d", &n, &d, &s) == 3) {
    auto a = matrix(n, d, 2 * d + 1, true), b = matrix(n, d, 2 * d + 2, false);
    double p = 1;
    for (int l = 0; l < s; l++)
      p *= arith::find_basis(s)->moduli[l];
    double R = .999 * std::sqrt(p / 2) - .5 * std::sqrt(n);
    auto da = steps(a, n, R), db = steps(b, n, R);
    Vec err(M);
#pragma omp parallel for
    for (int q = 0; q < M; q++) {
      uint64_t r = (uint64_t(q) + 1) * 0x9e3779b97f4a7c15ull;
      int i = (r >> 32) % n, j = (r & 0xffffffff) % n;
      __float128 ref = 0, abs_sum = 0, approx = 0;
      double sa = da[i], sb = db[j];
      for (int h = 0; h < n; h++) {
        double x = a[i * n + h], y = b[j * n + h];
        __float128 term = __float128(x) * y;
        ref += term;
        abs_sum += term < 0 ? -term : term;
        double ax = std::nearbyint(x / sa) * sa,
               by = std::nearbyint(y / sb) * sb;
        approx += __float128(ax) * by;
      }
      err[q] = std::abs(double((ref - double(approx)) / abs_sum)) * 0x1p53;
    }
    double ss = 0;
    for (double e : err)
      ss += e * e;
    printf("%d,%d,%d,%.9g,%.9g\n", n, d, s,
           *std::max_element(err.begin(), err.end()), std::sqrt(ss / M));
    fflush(stdout);
  }
}
