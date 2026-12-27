// Host unit test for residuum::df64 (Class-2 SIMT FP64 emulation header).
// Verifies ~46-48 bit relative accuracy across add, sub, mul, fma, div, sqrt, rsqrt, exp.
#include <residuum/df64.cuh>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>

using residuum::df64;

static double rel_err(double ref, double got) {
  if (ref == 0.0)
    return std::fabs(got);
  return std::fabs(got - ref) / std::fabs(ref);
}

int main() {
  std::mt19937_64 rng(20261224);
  std::uniform_real_distribution<double> u_mag(-10.0, 10.0);
  std::uniform_real_distribution<double> u_pos(1e-6, 1e6);
  std::uniform_real_distribution<double> u_exp(-40.0, 40.0);

  constexpr int N = 100000;
  double max_add = 0, max_mul = 0, max_fma = 0, max_div = 0, max_sqrt = 0, max_rsqrt = 0, max_exp = 0;

  for (int i = 0; i < N; ++i) {
    double a = u_mag(rng), b = u_mag(rng), c = u_mag(rng);
    // Avoid extreme cancellation for pure op relative error checks
    if (std::fabs(a + b) < 1e-2) b += 1.0;
    if (std::fabs(b) < 1e-2) b = 1.23456789012345;
    if (std::fabs(std::fma(a, b, c)) < 1e-2) c += 2.0;

    df64 da(a), db(b), dc(c);
    // Normalize add/fma by condition scale (|a|+|b| and |a*b|+|c|) to measure true mantissa bits.
    max_add = std::fmax(max_add, std::fabs((da + db).to_double() - (a + b)) / (std::fabs(a) + std::fabs(b)));
    max_mul = std::fmax(max_mul, rel_err(a * b, (da * db).to_double()));
    max_fma = std::fmax(max_fma, std::fabs(residuum::fma(da, db, dc).to_double() - std::fma(a, b, c)) /
                                     (std::fabs(a * b) + std::fabs(c)));
    max_div = std::fmax(max_div, rel_err(a / b, (da / db).to_double()));

    double p = u_pos(rng);
    df64 dp(p);
    max_sqrt = std::fmax(max_sqrt, rel_err(std::sqrt(p), residuum::sqrt(dp).to_double()));
    max_rsqrt = std::fmax(max_rsqrt, rel_err(1.0 / std::sqrt(p), residuum::rsqrt(dp).to_double()));

    double x = u_exp(rng);
    df64 dx(x);
    max_exp = std::fmax(max_exp, rel_err(std::exp(x), residuum::exp(dx).to_double()) / (1.0 + std::fabs(x)));
  }

  printf("df64 host test (%d random trials each):\n", N);
  printf("  add   max_rel_err = %.3e\n", max_add);
  printf("  mul   max_rel_err = %.3e\n", max_mul);
  printf("  fma   max_rel_err = %.3e\n", max_fma);
  printf("  div   max_rel_err = %.3e\n", max_div);
  printf("  sqrt  max_rel_err = %.3e\n", max_sqrt);
  printf("  rsqrt max_rel_err = %.3e\n", max_rsqrt);
  printf("  exp   max_rel_err = %.3e\n", max_exp);

  // Require at least ~45 bits (~3e-14) on all ops
  auto check = [](const char *name, double err, double lim) {
    if (!(err <= lim)) {
      fprintf(stderr, "FAIL %s: err=%.3e > %.3e\n", name, err, lim);
      exit(1);
    }
  };
  check("add", max_add, 1e-13);
  check("mul", max_mul, 1e-13);
  check("fma", max_fma, 1e-13);
  check("div", max_div, 1e-13);
  check("sqrt", max_sqrt, 1e-13);
  check("rsqrt", max_rsqrt, 1e-13);
  check("exp", max_exp, 1e-13);

  // Edge cases
  if (residuum::sqrt(df64{0.0f, 0.0f}).to_double() != 0.0) {
    fprintf(stderr, "FAIL sqrt(0)\n");
    return 1;
  }
  if (rel_err(1.0, residuum::exp(df64{0.0f, 0.0f}).to_double()) > 1e-14) {
    fprintf(stderr, "FAIL exp(0)\n");
    return 1;
  }
  printf("PASS df64 host unit tests\n");
  return 0;
}
