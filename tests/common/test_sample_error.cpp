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
  { // the largest finite number has no finite neighbour above; its ulp is 2^971
    const double a = std::numeric_limits<double>::max(), b = 1, zero = 0, below = std::nextafter(a, 0);
    const SampleTruth t = sample_truth(&a, &b, 1, 4);
    double ulp, elem;
    sample_error(t, &a, &ulp, &elem);
    CHECK(ulp == 0 && elem == 0 && sample_contract(t, &a) == 0 && sample_rms(t, &a) == 0);
    sample_error(t, &below, &ulp, &elem);
    CHECK(ulp == 1 && elem > 0 && std::fabs(sample_contract(t, &below) - 2. / 3) < 1e-9); // bound: 2^971 + 2^970
    sample_error(t, &zero, &ulp, &elem);
    CHECK(ulp > 1e15 && elem == 1 && sample_contract(t, &zero) > 1e15 && sample_rms(t, &zero) == 1);
  }
  { // AB beyond the range: Inf is the rounded value, everything else is wrong
    const double a = std::numeric_limits<double>::max(), b = 2, nan = NAN, minus = -inf;
    const SampleTruth t = sample_truth(&a, &b, 1, 4);
    double ulp, elem;
    sample_error(t, &inf, &ulp, &elem);
    CHECK(ulp == 0 && elem == 0 && sample_contract(t, &inf) == 0 && sample_rms(t, &inf) == 0);
    for (const double *c : {&nan, &minus}) {
      sample_error(t, c, &ulp, &elem);
      CHECK(ulp == inf && elem == inf && sample_contract(t, c) == inf && sample_rms(t, c) == inf);
    }
    sample_error(t, &a, &ulp, &elem);
    CHECK(ulp > 1e15 && elem == 0.5 && sample_contract(t, &a) > 1e15);
  }
  { // an operand that is not finite: only the same kind of result is right
    const double a = NAN, b = 1, one = 1;
    const SampleTruth t = sample_truth(&a, &b, 1, 4);
    double ulp, elem;
    sample_error(t, &a, &ulp, &elem);
    CHECK(ulp == 0 && elem == 0 && sample_contract(t, &a) == 0 && sample_rms(t, &a) == 0);
    sample_error(t, &one, &ulp, &elem);
    CHECK(ulp == inf && elem == inf && sample_contract(t, &one) == inf && sample_rms(t, &one) == inf);
  }
  { // every term 0: all four measures see a wrong result
    const double a = 0, b = 5, one = 1;
    const SampleTruth t = sample_truth(&a, &b, 1, 4);
    double ulp, elem;
    sample_error(t, &a, &ulp, &elem);
    CHECK(ulp == 0 && elem == 0 && sample_rms(t, &a) == 0);
    sample_error(t, &one, &ulp, &elem);
    CHECK(ulp == inf && elem == inf && sample_rms(t, &one) == inf);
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
