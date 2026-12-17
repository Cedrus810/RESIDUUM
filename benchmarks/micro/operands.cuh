#pragma once
#include "atoms.cuh"
#include <bit>
#include <random>
namespace micro {
constexpr int depth[] = {16, 16, 16, 8, 32, 32, 32, 64, 32, 64};
constexpr int pool = 128;
struct Fragment {
  unsigned a[2], b[2], neg[2];
};
struct Tile {
  Fragment lanes[32];
};
// Exact integer alphabet. Packed sign inversion for the paired negative step
// is prepared outside the timed loop, including two's complement IMMA.
inline unsigned encode(int m, int x) {
  if (m == S4 || m == S8)
    return unsigned(x) & (m == S8 ? 255 : 15);
  if (!x)
    return 0;
  auto v = std::bit_cast<unsigned>(float(x));
  if (m == TF32)
    return v;
  if (m == BF16)
    return v >> 16;
  int f = m <= HalfAcc ? 10 : m == E5 ? 2 : m == MX4 ? 1 : 3;
  int bias = m <= HalfAcc || m == E5 ? 15 : m == MX4 ? 1 : 7;
  int w = 256 / depth[m];
  return ((v >> 31) << (w - 1)) |
         (((v & 0x7fffffff) - ((127u - bias) << 23)) >> (23 - f));
}
struct Inputs {
  Tile tile[pool]{};
  int values[pool][2][8][64]{};
  void fill(int m, bool random) {
    std::mt19937 gen(181);
    // FP16/BF16/TF32 use +-255 (beta=8 slices, 16*255^2 < 2^24) so toggle rates are comparable to INT8.
    int cap[] = {255, 3, 255, 255, 15, 7, 127, 7, 15, 3};
    int w = 256 / depth[m];
    for (int t = 0; t < pool; ++t)
      for (int j = 0; j < 2; ++j)
        for (int r = 0; r < 8; ++r)
          for (int h = 0; h < depth[m]; ++h) {
            int x = random ? int(gen() % (2 * cap[m] + 1)) - cap[m] : 1;
            values[t][j][r][h] = x;
            int word = h * w / 32, shift = h * w % 32;
            auto &lane = tile[t].lanes[r * 4 + word % 4];
            (j ? lane.b : lane.a)[word / 4] |= encode(m, x) << shift;
            if (!j)
              lane.neg[word / 4] |= encode(m, random ? -x : x) << shift;
          }
  }
  unsigned long long reference(int m, int warp, int lane, bool random,
                               int loops) const {
    unsigned long long total = 0;
    for (int chain = 0; chain < 4; ++chain) {
      int t = (warp * 4 + chain) % pool;
      for (int col = 0; col < 2; ++col) {
        int sum = 0;
        for (int h = 0; h < depth[m]; ++h)
          sum +=
              values[t][0][lane / 4][h] * values[t][1][(lane % 4) * 2 + col][h];
        sum *= random ? loops % 2 : loops;
        if (m == HalfAcc)
          total += 2ull * (encode(m, sum) << (16 * col));
        else
          total +=
              2ull * (m == S8 || m == S4 ? unsigned(sum)
                                         : std::bit_cast<unsigned>(float(sum)));
      }
    }
    return total;
  }
};
} // namespace micro
