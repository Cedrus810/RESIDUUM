// Sampled errors of a column-major product against __float128 dot
// products (113-bit significand; not exact, but far below binary64 rounding).
#include "../common/sample_error.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <thread>
SampleTruth sample_truth(const double *A, const double *B, int64_t n, int count) {
  return sample_truth(A, 1, n, B, 1, n, n, n, n, count);
}
SampleTruth sample_truth(const double *A, int64_t ai, int64_t ak, const double *B, int64_t bk,
                         int64_t bj, int64_t m, int64_t n, int64_t k, int count) {
  SampleTruth t;
  t.index.resize(count), t.value.resize(count), t.abs_sum.resize(count);
  std::vector<std::thread> pool;
  const int workers = 20;
  for (int w = 0; w < workers; ++w)
    pool.emplace_back([&, w] {
      for (int q = w; q < count; q += workers) {
        uint64_t r = (uint64_t(q) + 1) * 0x9e3779b97f4a7c15ull;
        int64_t i = int64_t((r >> 32) % uint64_t(m)), j = int64_t((r & 0xffffffff) % uint64_t(n));
        __float128 s = 0, a = 0;
        for (int64_t h = 0; h < k; ++h) {
          __float128 p = __float128(A[i * ai + h * ak]) * B[h * bk + j * bj];
          s += p;
          a += p < 0 ? -p : p;
        }
        t.index[q] = i + j * m, t.value[q] = s, t.abs_sum[q] = a;
      }
    });
  for (auto &x : pool)
    x.join();
  return t;
}
static double ulp_of(double x) {
  return std::nextafter(std::fabs(x), std::numeric_limits<double>::infinity()) - std::fabs(x);
}
void sample_error(const SampleTruth &t, const double *C, double *ulp,
                  double *elem) {
  *ulp = *elem = 0;
  for (size_t q = 0; q < t.index.size(); ++q) {
    double c = C[t.index[q]], ref = double(t.value[q]);
    if (!std::isfinite(c)) { // max() would drop a NaN
      *ulp = *elem = std::numeric_limits<double>::infinity();
      return;
    }
    __float128 e = t.value[q] - c;
    double d = double(e < 0 ? -e : e);
    if (ref != 0)
      *ulp = std::max(*ulp, d / ulp_of(ref));
    if (t.abs_sum[q] > 0)
      *elem = std::max(*elem, d / double(t.abs_sum[q]));
  }
}
double sample_contract(const SampleTruth &t, const double *C) {
  double worst = 0;
  for (size_t q = 0; q < t.index.size(); ++q) {
    const double c = C[t.index[q]];
    if (!std::isfinite(c))
      return std::numeric_limits<double>::infinity();
    const __float128 e = t.value[q] - c, d = e < 0 ? -e : e;
    if (d == 0)
      continue;
    // abs_sum = 0 means that every term is 0: the bound is 0 as well.
    const __float128 bound =
        t.abs_sum[q] * 0x1p-53 + __float128(ulp_of(double(t.value[q]))) / 2;
    worst = std::max(worst, t.abs_sum[q] == 0 ? std::numeric_limits<double>::infinity()
                                              : double(d / bound));
  }
  return worst;
}
