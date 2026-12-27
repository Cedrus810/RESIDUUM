// The benchmark's contract check (benchmarks/common/sample_error.h) on products whose
// exact value and bound are known by hand. g++ -std=gnu++20 with sample_error.cpp.
#include "../../benchmarks/common/sample_error.h"
#include <cmath>
#include <cstdio>
#include <limits>
#include <random>
static int failures;
#define CHECK(x) do { if (!(x)) printf("FAIL line %d: %s\n", __LINE__, #x), ++failures; } while (0)
int main() {
  const double inf = std::numeric_limits<double>::infinity();
  { // 1 x 1, AB = 1: bound = 2^-53 + ulp(1)/2 = 2^-52
    const double a = 1, b = 1;
    const SampleTruth t = sample_truth(&a, &b, 1, 4);
    const double exact = 1, one_ulp = 1 + 0x1p-52, two_ulp = 1 + 0x1p-51, nan = NAN;
    CHECK(sample_contract(t, &exact) == 0);
    CHECK(sample_contract(t, &one_ulp) == 1);
    CHECK(sample_contract(t, &two_ulp) == 2);
    CHECK(sample_contract(t, &nan) == inf);
    CHECK(sample_contract(t, &inf) == inf);
    double ulp, elem;
    sample_error(t, &nan, &ulp, &elem);
    CHECK(ulp == inf && elem == inf);
    sample_error(t, &one_ulp, &ulp, &elem);
    CHECK(ulp == 1 && elem == 0x1p-52);
  }
  { // cancellation: AB = 0 but |A||B| = 2, so 2^-52 is still allowed
    const double a[2] = {1, 1}, b[2] = {1, -1}, small = 0x1p-52, large = 0x1p-50;
    const SampleTruth t = sample_truth(a, 1, 1, b, 1, 2, 1, 1, 2, 4);
    CHECK(sample_contract(t, &small) <= 1);
    CHECK(sample_contract(t, &large) > 1);
  }
  { // every term 0: only an exact 0 keeps the contract
    const double a = 0, b = 5, zero = 0, tiny = 5e-324;
    const SampleTruth t = sample_truth(&a, &b, 1, 4);
    CHECK(sample_contract(t, &zero) == 0);
    CHECK(sample_contract(t, &tiny) == inf);
  }
  { // strides: C = A^T B with m, n, k all different, integers, so C is exact
    const int64_t m = 5, n = 7, k = 11;
    std::vector<double> A(size_t(m * k)), B(size_t(k * n)), C(size_t(m * n));
    std::mt19937 rng(1);
    for (double &x : A) x = double(int(rng() % 201)) - 100;
    for (double &x : B) x = double(int(rng() % 201)) - 100;
    for (int64_t j = 0; j < n; ++j)
      for (int64_t i = 0; i < m; ++i)
        for (int64_t h = 0; h < k; ++h)
          C[size_t(i + j * m)] += A[size_t(h + i * k)] * B[size_t(h + j * k)];
    const SampleTruth t = sample_truth(A.data(), k, 1, B.data(), 1, k, m, n, k, 200);
    CHECK(sample_contract(t, C.data()) == 0);
    for (double &x : C) x += 1;
    CHECK(sample_contract(t, C.data()) > 1);
  }
  puts(failures ? "FAILED" : "sample_error: all passed");
  return failures != 0;
}
