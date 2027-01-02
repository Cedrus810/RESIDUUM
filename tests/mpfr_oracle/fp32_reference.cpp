// The six INT8 products of src/kernels/sm120/fp32 (host reference) against the exact product:
// the bound that follows from the slices, and the errors next to an FP32 FMA loop.
#include "common/fp32_reference.h"
#include "common/check.h"
#include <cstdio>
#include <numbers>
#include <string>
using namespace residuum::test;
// A product of two binary32 is exact in binary64 and a multiple of 2^-298 below 2^256: with 2^17
// of them 640 bits hold every sum.
class Exact {
  mpfr_t x;

public:
  Exact() { mpfr_init2(x, 640), mpfr_set_zero(x, 1); }
  Exact(const Exact &) = delete;
  ~Exact() { mpfr_clear(x); }
  void add(float a, float b) { CHECK(mpfr_add_d(x, x, double(a) * double(b), MPFR_RNDN) == 0); }
  float rounded() const { return mpfr_get_flt(x, MPFR_RNDN); } // once, subnormal results too
  double value() const { return mpfr_get_d(x, MPFR_RNDN); }
  double error(float c) const {
    mpfr_t d;
    mpfr_init2(d, 640);
    CHECK(mpfr_d_sub(d, c, x, MPFR_RNDN) == 0);
    const double e = mpfr_get_d(d, MPFR_RNDN);
    mpfr_clear(d);
    return e;
  }
};
static void test_rounding() {
  auto sum = [](std::vector<std::pair<float, float>> v) {
    Exact x;
    for (auto [a, b] : v)
      x.add(a, b);
    return std::pair(x.rounded(), float(x.value()));
  };
  const float ulp = 0x1p-23f, least = 0x1p-149f;
  // Just above a tie: binary64 in between loses the last term and rounds to even.
  CHECK(sum({{1, 1}, {0x1p-12f, 0x1p-12f}, {0x1p-30f, 0x1p-30f}}) == std::pair(1 + ulp, 1.f));
  CHECK(sum({{1, 1}, {0x1p-12f, 0x1p-12f}}).first == 1);
  CHECK(sum({{0x1p-75f, 0x1p-75f}}).first == 0);
  CHECK(sum({{0x1p-75f, 0x1p-75f}, {0x1p-110f, 0x1p-110f}}) == std::pair(least, 0.f));
  // Nothing is lost next to the largest products.
  const float big = 0x1.fffffep127f;
  CHECK(sum({{big, big}, {least, 1}, {-big, big}}).first == least);
}
static void test_errors(const std::string &kind, int k) {
  const int size = 24, seeds = 10; // rows and columns per seed; the data of sweep.py of D1
  double six = 0, loop = 0, best = 0, all = 0, worst = 0;
  for (int seed = 0; seed < seeds; ++seed) {
    std::mt19937_64 rng(uint64_t(seed) << 32 | uint32_t(k));
    std::uniform_real_distribution<double> u(-1, 1);
    std::normal_distribution<double> g;
    std::vector<float> a(size_t(size) * k), b(a.size());
    for (auto *x : {&a, &b})
      for (float &v : *x)
        v = float(kind == "uniform" ? u(rng) : g(rng));
    if (kind == "hartley") // an orthonormal real Fourier basis, highest frequencies first
      for (int i = 0; i < size; ++i)
        for (int h = 0; h < k; ++h) {
          const int f = (i < size / 2 ? 1 : -1) * (k / 2 - i % (size / 2));
          const double t = 2 * std::numbers::pi * f * h / k;
          a[size_t(i) * k + h] = float((std::cos(t) + std::sin(t)) / std::sqrt(k));
        }
    const HostSlices sa = slice(a, size, k), sb = slice(b, size, k);
    const auto c = product(sa, sb);
    for (int i = 0; i < size; ++i)
      for (int j = 0; j < size; ++j) {
        Exact r;
        float s = 0;
        for (int h = 0; h < k; ++h) {
          const float x = a[size_t(i) * k + h], y = b[size_t(j) * k + h];
          r.add(x, y), s = std::fma(x, y, s);
        }
        const float z = c[size_t(i) * size + j];
        // Per term, in units of the last slices: the dropped digit products are at most
        // 2 * 2^14 * 2^8 + 2^14, rounding both factors to integers below 2^23 costs 2^23.
        const double bound = k * std::ldexp(0x1p24 + 0x1p14, sa.e[size_t(i)] + sb.e[size_t(j)] - 32) +
                             (std::nextafter(std::fabs(z), INFINITY) - std::fabs(z)) / 2;
        const double e = r.error(z);
        CHECK(std::fabs(e) <= bound);
        worst = std::max(worst, std::fabs(e) / bound);
        six += e * e, loop += std::pow(r.error(s), 2), best += std::pow(r.error(r.rounded()), 2);
        all += r.value() * r.value();
      }
  }
  printf("%-8s K=%-5d relative RMS error: six products %.2e, FMA loop %.2e, rounded once %.2e; at most %.2f of the bound\n",
         kind.c_str(), k, std::sqrt(six / all), std::sqrt(loop / all), std::sqrt(best / all), worst);
}
int main() {
  test_rounding();
  for (const char *kind : {"uniform", "normal", "hartley"})
    for (int k : {96, 192, 1024})
      test_errors(kind, k);
}
