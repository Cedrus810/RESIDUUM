// The FP32 product from six INT8 slices (src/kernels/sm120/fp32) against an integer host
// reference, bit by bit: slices and exponents, then the product. Other GPUs than SM120 stop after
// the slices.
#include "common/fp32_reference.h"
#include "kernels/sm120/fp32/gemm_6x8.cuh"
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
using namespace residuum::sm120::fp32;
using residuum::test::HostSlices, residuum::test::product, residuum::test::slice;
#define REQUIRE(x) do { if (!(x)) fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x), exit(1); } while (0)
template <class T> struct Dev { // with a canary on both sides
  static constexpr size_t kGuard = 256;
  size_t n;
  uint8_t *base = nullptr;
  explicit Dev(size_t n) : n(n) {
    REQUIRE(!cudaMalloc(&base, n * sizeof(T) + 2 * kGuard) && !cudaMemset(base, 0xa5, n * sizeof(T) + 2 * kGuard));
  }
  explicit Dev(const std::vector<T> &x) : Dev(x.size()) { REQUIRE(!cudaMemcpy(ptr(), x.data(), n * sizeof(T), cudaMemcpyHostToDevice)); }
  Dev(const Dev &) = delete;
  ~Dev() { cudaFree(base); }
  T *ptr() const { return reinterpret_cast<T *>(base + kGuard); }
  std::vector<T> read() const {
    std::vector<uint8_t> all(n * sizeof(T) + 2 * kGuard);
    REQUIRE(!cudaDeviceSynchronize() && !cudaMemcpy(all.data(), base, all.size(), cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < kGuard; ++i)
      REQUIRE(all[i] == 0xa5 && all[all.size() - 1 - i] == 0xa5);
    std::vector<T> x(n);
    std::memcpy(x.data(), all.data() + kGuard, n * sizeof(T));
    return x;
  }
};
struct Packed {
  Dev<int8_t> planes;
  Dev<int32_t> exp;
  Dev<Spread> spread;
  Dev<Vector> scratch;
  Sliced s;
  Packed(int count, int k)
      : planes(size_t(3 * count * pitch_of(k))), exp(size_t(count)), spread(1), scratch(size_t(count)),
        s{planes.ptr(), exp.ptr(), count, k, pitch_of(k)} {}
};
// vectors: count x k. Stored as rows or as columns, with a padded leading dimension.
static void run_pack(Packed &p, const std::vector<float> &v, bool rows, int extra) {
  const int count = p.s.count, k = p.s.k, ld = (rows ? k : count) + extra;
  std::vector<float> X(size_t(rows ? count : k) * ld, NAN); // the padding must not be read
  for (int i = 0; i < count; ++i)
    for (int h = 0; h < k; ++h)
      X[rows ? size_t(i) * ld + h : size_t(h) * ld + i] = v[size_t(i) * k + h];
  const Dev<float> x(X);
  REQUIRE(!pack(nullptr, rows, x.ptr(), ld, p.s, p.spread.ptr(), p.scratch.ptr()));
  REQUIRE(!cudaDeviceSynchronize());
}
static void check_pack(const Packed &p, const HostSlices &want) {
  const Spread x = p.spread.read()[0], &y = Spread{want.sum, want.most, want.nonzero, 0};
  REQUIRE(!x.nonfinite && x.nonzero == y.nonzero && x.sum == y.sum && x.most == y.most);
  REQUIRE(p.exp.read() == want.e);
  const auto got = p.planes.read();
  for (int l = 0; l < 3; ++l)
    for (int i = 0; i < want.count; ++i)
      for (int64_t h = 0; h < p.s.pitch; ++h) {
        const int8_t x = got[size_t((int64_t(l) * want.count + i) * p.s.pitch + h)];
        REQUIRE(x == (h < want.k ? want.d[l][size_t(i) * want.k + size_t(h)] : int8_t(0xa5))); // padding untouched
      }
}
enum Kind { kUniform, kNormal, kWide, kTiny, kHuge, kZeros, kTies, kKinds };
static std::vector<float> data(Kind kind, int count, int k, unsigned seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> u(-1, 1);
  std::normal_distribution<float> g;
  std::vector<float> v(size_t(count) * k);
  for (int i = 0; i < count; ++i) {
    const float scale = kind == kTiny ? std::ldexp(1.f, -110 - i % 40) : kind == kHuge ? std::ldexp(1.f, 60 + i % 67) : 1;
    for (int h = 0; h < k; ++h) {
      float x = kind == kNormal ? g(rng) : u(rng);
      if (kind == kWide)
        x *= std::exp(8 * g(rng));
      if (kind == kZeros && (i % 3 == 0 || rng() % 2))
        x = i % 2 ? -0.f : 0.f;
      if (kind == kTies) // halves of the unit, and the largest integer itself
        x = h ? float(int(rng() % 16777216) - 8388608) * 0.5f : (i % 2 ? 8355711.f : 8355710.5f);
      v[size_t(i) * k + h] = x * scale;
    }
  }
  return v;
}

static void test_pack() {
  int count = 0;
  for (auto [n, k] : {std::pair{1, 1}, {3, 63}, {33, 64}, {31, 65}, {130, 257}, {257, 131}, {40, 1000}})
    for (int kind = 0; kind < kKinds; ++kind)
      for (bool rows : {true, false}) {
        const auto v = data(Kind(kind), n, k, unsigned(100 + ++count));
        Packed p(n, k);
        run_pack(p, v, rows, count % 3 * 5);
        check_pack(p, slice(v, n, k));
      }
  // Around the largest integer: every mantissa near the threshold, and near the powers of two.
  std::vector<float> v;
  for (float at : {8355711.f, 8388608.f, 4194304.f, 0x1p-126f, 0x1p-149f, 0x1p-140f, 0x1.fffffep127f})
    for (int d = -40; d <= 40; ++d) {
      const float x = std::bit_cast<float>(std::bit_cast<int32_t>(at) + d);
      if (std::isfinite(x) && x > 0)
        v.push_back(x);
    }
  Packed p(int(v.size()), 1);
  run_pack(p, v, true, 0);
  check_pack(p, slice(v, int(v.size()), 1));
  int refused = 0;
  for (float bad : {NAN, -NAN, INFINITY, -INFINITY})
    for (bool rows : {true, false}) {
      auto w = data(kUniform, 70, 300, 9);
      w[size_t(69 * 300 + 299 - 7 * refused)] = bad;
      Packed q(70, 300);
      run_pack(q, w, rows, 0);
      const Spread x = q.spread.read()[0];
      REQUIRE(x.nonfinite == 1 && !accurate(x, x, 300));
      ++refused;
    }
  printf("PASS slices and exponents == host, %d matrices, %zu thresholds; %d times Inf or NaN seen\n", count, v.size(), refused);
}

// What calibrate.py found: data of ordinary spread pass, wide data do not.
static void test_verdict() {
  std::mt19937 rng(3);
  std::normal_distribution<float> g;
  const int n = 300, k = 512;
  auto spread = [&](float phi, bool rows) {
    std::vector<float> v(size_t(n) * k);
    for (int i = 0; i < n; ++i) {
      const float size = std::exp(4 * g(rng)); // of the whole vector: harmless
      for (int h = 0; h < k; ++h)
        v[size_t(i) * k + h] = size * g(rng) * std::exp(phi * g(rng));
    }
    Packed p(n, k);
    run_pack(p, v, rows, 0);
    return p.spread.read()[0];
  };
  for (int i = 0; i < 20; ++i)
    REQUIRE(accurate(spread(0, true), spread(0, false), k));
  for (float phi : {.5f, 1.f, 2.f})
    for (int i = 0; i < 5; ++i)
      REQUIRE(!accurate(spread(phi, true), spread(phi, false), k));
  for (int i = 0; i < 5; ++i)
    REQUIRE(!accurate(spread(0, true), spread(1, false), k) && !accurate(spread(1, true), spread(0, false), k));
  REQUIRE(accurate(Spread{}, spread(2, true), k)); // a zero operand
  puts("PASS spread: normal data accepted, wide data refused");
}

static void check_product(const std::vector<float> &u, const std::vector<float> &v, int m, int n, int k, int extra,
                          int shift) {
  Packed a(m, k), b(n, k);
  run_pack(a, u, true, 0);
  run_pack(b, v, false, 0);
  const auto want = product(slice(u, m, k), slice(v, n, k));
  const int ldc = n + extra;
  const Dev<float> C(size_t(m) * ldc + shift);
  const Dev<int64_t> sum(sum_bytes(m, n, k) / 8 + 1);
  REQUIRE(!gemm(nullptr, a.s, b.s, C.ptr() + shift, ldc, sum.ptr()));
  const auto got = C.read();
  const uint32_t canary = 0xa5a5a5a5u;
  for (int i = 0; i < m; ++i)
    for (int j = 0; j < ldc; ++j) {
      const uint32_t x = std::bit_cast<uint32_t>(got[size_t(i) * ldc + j + shift]);
      const uint32_t y = j < n ? std::bit_cast<uint32_t>(want[size_t(i) * n + j]) : canary;
      if (x != y)
        fprintf(stderr, "m=%d n=%d k=%d extra=%d shift=%d at (%d, %d): %08x, want %08x\n", m, n, k, extra, shift, i, j, x, y), exit(1);
    }
  for (int i = 0; i < shift; ++i)
    REQUIRE(std::bit_cast<uint32_t>(got[size_t(i)]) == canary);
}
static void test_product(bool small) {
  int count = 0;
  const int shapes[][3] = {{1, 1, 1},       {128, 128, 64},  {128, 128, 65},   {129, 131, 133}, {127, 256, 128},
                           {256, 128, 192}, {300, 520, 100}, {1025, 140, 300}, {640, 384, 512}};
  for (auto &sh : shapes)
    for (int kind = 0; kind < kKinds; ++kind) {
      if (small && (sh[0] > 300 || kind > 2))
        continue;
      ++count;
      check_product(data(Kind(kind), sh[0], sh[2], unsigned(500 + count)), data(Kind(count % kKinds), sh[1], sh[2], unsigned(900 + count)),
                    sh[0], sh[1], sh[2], count % 2 * 4, count % 5 == 0 ? 1 : 0);
    }
  // The largest third sum: digits -126, -128, -128 on both sides, after one element that sets the
  // scale. In one piece it fits up to K = 43648 terms, and with two segments beyond.
  for (int k : {kMostK, kMostK + 1, 70000}) {
    if (small && k != kMostK + 1)
      continue;
    std::vector<float> u(size_t(3 * k), -(126 * 65536 + 128 * 256 + 128.f));
    for (int i = 0; i < 3; ++i)
      u[size_t(i) * k] = 8355711.f;
    std::vector<float> v = u;
    for (int h = 0; h < k; ++h) // the other sign for one row of A
      u[size_t(k + h)] *= -1;
    check_product(u, v, 3, 3, k, 0, 0);
    check_product(data(kNormal, 130, k, 7), data(kUniform, 129, k, 8), 130, 129, k, 0, 0);
    count += 2;
  }
  printf("PASS fused product == host, %d products\n", count);
}

int main(int argc, char **argv) {
  const bool small = argc > 1 && !std::strcmp(argv[1], "--memcheck");
  test_pack();
  test_verdict();
  int device = 0, major = 0;
  REQUIRE(!cudaGetDevice(&device) && !cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
  if (major < 12)
    return puts("no SM120 here: the product was not tested"), 0;
  test_product(small);
  puts("ALL FP32 SLICE TESTS PASSED");
}
