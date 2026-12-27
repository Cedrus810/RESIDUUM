// TMA modular GEMM against exact host dot products: block and plane edges,
// K tails, ldr padding, unaligned outputs, extreme residues over several
// INT32 chunks, and full-matrix equality with the cp.async kernel.
#include "kernels/sm120/int8_gemm/modgemm.h"
#include "kernels/sm120/int8_gemm/modgemm_tma.cuh"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>
using namespace residuum::sm120;
#define REQUIRE(c)                                                             \
  do {                                                                         \
    if (!(c)) {                                                                \
      fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #c);              \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)
template <class T> struct Dev {
  T *p = nullptr;
  size_t n;
  explicit Dev(size_t count) : n(count) { REQUIRE(!cudaMalloc(&p, n * sizeof(T))); }
  explicit Dev(const std::vector<T> &h) : Dev(h.size()) {
    REQUIRE(!cudaMemcpy(p, h.data(), n * sizeof(T), cudaMemcpyHostToDevice));
  }
  std::vector<T> read() const {
    std::vector<T> h(n);
    REQUIRE(!cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
  }
  ~Dev() { cudaFree(p); }
};
static const uint32_t kMod[3] = {255, 191, 3};

// extreme: every product is +R^2, the fastest possible INT32 growth.
static void check(int64_t m, int64_t n, int64_t k, int64_t ldr, int shift,
                  bool extreme, const int (&chunks)[3], uint64_t seed) {
  std::vector<int8_t> A(size_t(3 * m * k)), B(size_t(3 * n * k));
  std::mt19937_64 rng(seed);
  for (int l = 0; l < 3; ++l) {
    int R = int(kMod[l] - 1) / 2;
    auto fill = [&](std::vector<int8_t> &x, int64_t rows) {
      for (int64_t i = 0; i < rows * k; ++i)
        x[size_t(l * rows * k + i)] =
            int8_t(extreme ? R : int(rng() % uint64_t(2 * R + 1)) - R);
    };
    fill(A, m);
    fill(B, n);
  }
  Dev<int8_t> dA(A), dB(B);
  size_t total = size_t(3 * n * ldr + 64);
  std::vector<uint8_t> canary(total, 0xee), want = canary;
  Dev<uint8_t> dR(canary);
  std::vector<std::thread> pool;
  for (int w = 0; w < 16; ++w)
    pool.emplace_back([&, w] {
      for (int64_t q = w; q < 3 * n; q += 16) {
        int l = int(q / n);
        for (int64_t i = 0; i < m; ++i) {
          int64_t s = 0;
          const int8_t *a = &A[size_t((l * m + i) * k)], *b = &B[size_t(q * k)];
          for (int64_t h = 0; h < k; ++h)
            s += int(a[h]) * int(b[h]);
          s %= int64_t(kMod[l]);
          want[size_t(shift + q * ldr + i)] = uint8_t(s < 0 ? s + kMod[l] : s);
        }
      }
    });
  for (auto &t : pool)
    t.join();
  REQUIRE(!modgemm_tn_batched(nullptr, 3, kMod, chunks, m, n, k, dA.p, dB.p,
                              dR.p + shift, ldr));
  REQUIRE(!cudaDeviceSynchronize());
  if (dR.read() != want) {
    fprintf(stderr, "WRONG m=%lld n=%lld k=%lld ldr=%lld shift=%d extreme=%d\n",
            (long long)m, (long long)n, (long long)k, (long long)ldr, shift,
            extreme);
    exit(1);
  }
}

int main(int argc, char **argv) {
  const bool mem = argc > 1 && !std::strcmp(argv[1], "--memcheck");
  const int safe[3] = {133120, 237888, 1 << 21}, tiny[3] = {256, 320, 384};
  int count = 0;
  for (int64_t m : {129, 255, 256, 257, 512, 700})
    for (int64_t n : {1, 127, 128, 129, 300})
      for (int64_t k : {16, 112, 128, 144, 256, 1040}) {
        if (mem && (m > 257 || n > 129 || k > 256))
          continue;
        // Cycle through tight/padded/aligned ldr, pointer shift and chunking.
        int v = count++;
        int64_t ldr = v % 3 == 0 ? m : v % 3 == 1 ? m + 5 : (m + 31) / 16 * 16;
        for (int rows : {128, 256}) {
          tma::forced_rows = rows;
          tma::forced_group = v % 4 == 3 ? 16 : v % 4; // the default, 1, 2, more than there are
          check(m, n, k, ldr, v % 4 == 3 ? 1 : 0, false, v % 2 ? tiny : safe, uint64_t(v));
        }
      }
  tma::forced_group = 0;
  printf("PASS %d shapes x 3 moduli x blocks of 128 and 256 rows vs exact host products (canary intact)\n",
         count);
  if (!mem) {
    // K on, just above and at twice the safe chunk, all products +R^2.
    for (int rows : {128, 256})
      for (int64_t k : {133120, 133136, 266240, 399360}) {
        tma::forced_rows = rows;
        check(130, 3, k, 144, 0, true, safe, 1);
      }
    printf("PASS extreme same-sign residues over 1-4 INT32 chunks\n");
    const int64_t N = 4096;
    const int s = 4;
    const uint32_t mod[s] = {255, 253, 199, 191};
    int chunks[s] = {133120, 135232, 219072, 237888}, multi[s] = {512, 1024, 640, 2048};
    std::vector<int8_t> x(size_t(s * N * N)), y(x.size());
    std::mt19937_64 rng(7);
    for (size_t i = 0; i < x.size(); ++i)
      x[i] = int8_t(int(rng() % 189) - 94), y[i] = int8_t(int(rng() % 189) - 94);
    Dev<int8_t> dx(x), dy(y);
    Dev<uint8_t> r0(x.size()), r1(x.size());
    REQUIRE(!modgemm_tn_batched_cpasync(nullptr, s, mod, chunks, N, N, N, dx.p,
                                        dy.p, r0.p, N));
    auto want = r0.read();
    for (int v = 0; v < 4; ++v) {
      const int *c = v & 1 ? multi : chunks;
      tma::forced_rows = v & 2 ? 128 : 256;
      REQUIRE(!cudaMemset(r1.p, 0xff, r1.n));
      REQUIRE(!modgemm_tn_batched(nullptr, s, mod, c, N, N, N, dx.p, dy.p, r1.p, N));
      REQUIRE(r1.read() == want);
    }
    for (int group : {1, 2, 3, 8, 16, 64}) { // the order of the blocks changes nothing
      tma::forced_group = group;
      REQUIRE(!cudaMemset(r1.p, 0xff, r1.n));
      REQUIRE(!modgemm_tn_batched(nullptr, s, mod, chunks, N, N, N, dx.p, dy.p, r1.p, N));
      REQUIRE(r1.read() == want);
    }
    tma::forced_group = 0;
    printf("PASS 4096^3 x 4 moduli == cp.async kernel (one and many chunks)\n");
  }
  printf("ALL TMA MODGEMM TESTS PASSED\n");
}
