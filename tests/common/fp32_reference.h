#pragma once
// Host reference of src/kernels/sm120/fp32: the same slices, sums and single rounding in plain
// integers, without CUDA. The GPU has to agree bit by bit.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <vector>
namespace residuum::test {
// reference.py with b = 8: d[s][v * k + h], v[h] ~ 2^e (d0 + d1 / 2^8 + d2 / 2^16).
struct HostSlices {
  int count, k;
  std::vector<int32_t> d[3];
  std::vector<int32_t> e;
  // Peaks as pack() reports them: of peak^2 in units of 2^-16 over the nonzero vectors.
  unsigned long long sum = 0, most = 0;
  uint32_t nonzero = 0;
};
inline HostSlices slice(const std::vector<float> &v, int count, int k) {
  HostSlices s{count, k, {}, std::vector<int32_t>(size_t(count))};
  for (auto &d : s.d)
    d.resize(v.size());
  for (int i = 0; i < count; ++i) {
    double big = 0;
    for (int h = 0; h < k; ++h)
      big = std::max(big, std::fabs(double(v[size_t(i) * k + h])));
    int unit = 0;
    if (big > 0)
      std::frexp(big / 8355711., &unit);
    s.e[size_t(i)] = unit + 16;
    for (int h = 0; h < k; ++h) {
      const size_t at = size_t(i) * k + h;
      int64_t n = int64_t(std::nearbyint(std::ldexp(double(v[at]), -unit)));
      for (int l = 2; l; --l) {
        const int64_t d = ((n + 128) % 256 + 256) % 256 - 128;
        s.d[l][at] = int32_t(d), n = (n - d) / 256;
      }
      if (n < -127 || n > 127)
        std::abort();
      s.d[0][at] = int32_t(n);
    }
    if (big > 0) {
      uint64_t top = 0, sum = 0;
      for (int h = 0; h < k; ++h) {
        const uint64_t c = uint64_t(std::fabs(std::nearbyint(std::ldexp(double(v[size_t(i) * k + h]), -unit)))) >> 8;
        top = std::max(top, c), sum += c * c;
      }
      const float peak = float(top * top) * float(k) / float(sum) * 65536.f;
      s.sum += uint64_t(peak), s.most = std::max(s.most, (unsigned long long)peak), ++s.nonzero;
    }
  }
  return s;
}
inline std::vector<float> product(const HostSlices &a, const HostSlices &b) {
  std::vector<float> c(size_t(a.count) * b.count);
  for (int i = 0; i < a.count; ++i)
    for (int j = 0; j < b.count; ++j) {
      int64_t p[3] = {};
      for (int x = 0; x < 3; ++x)
        for (int y = 0; x + y < 3; ++y) {
          const int32_t *u = &a.d[x][size_t(i) * a.k], *v = &b.d[y][size_t(j) * b.k];
          int64_t sum = 0;
          for (int h = 0; h < a.k; ++h)
            sum += u[h] * v[h];
          p[x + y] += sum;
        }
      c[size_t(i) * b.count + j] =
          std::ldexp(float(p[0] * 65536 + p[1] * 256 + p[2]), a.e[size_t(i)] + b.e[size_t(j)] - 16);
    }
  return c;
}
} // namespace residuum::test
