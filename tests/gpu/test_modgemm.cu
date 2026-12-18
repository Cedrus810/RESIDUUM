#include "arithmetic/reference/gemm_ref.h"
#include "arithmetic/rns/residue.h"
#include "kernels/sm120/int8_gemm/modgemm.h"
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <fstream>
#include <random>
#include <string>
#include <vector>

using namespace residuum::arith;
using namespace residuum::sm120;

#define REQUIRE(cond)                                                          \
  do {                                                                         \
    if (!(cond)) {                                                             \
      fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);          \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)

#define CUDA_OK(call)                                                          \
  do {                                                                         \
    cudaError_t err = (call);                                                  \
    if (err != cudaSuccess) {                                                  \
      fprintf(stderr, "CUDA FAIL %s:%d %s: %s\n", __FILE__, __LINE__, #call,   \
              cudaGetErrorString(err));                                        \
      exit(2);                                                                 \
    }                                                                          \
  } while (0)

static std::vector<uint8_t> cpu_modgemm(int64_t m, int64_t n, int64_t k,
                                        uint32_t p, const int8_t *A,
                                        const int8_t *B) {
  std::vector<uint8_t> R(size_t(m) * size_t(n));
  for (int64_t j = 0; j < n; ++j) {
    for (int64_t i = 0; i < m; ++i) {
      int64_t acc = 0;
      for (int64_t h = 0; h < k; ++h)
        acc += int64_t(A[i + h * m]) * int64_t(B[h + j * k]);
      int64_t r = acc % int64_t(p);
      if (r < 0)
        r += int64_t(p);
      R[size_t(i + j * m)] = static_cast<uint8_t>(r);
    }
  }
  return R;
}

static void run_and_check(const ModGemmConfig &cfg, uint32_t p, int64_t m,
                          int64_t n, int64_t k, const int8_t *hA,
                          const int8_t *hB, const uint8_t *expected,
                          int64_t ldr, bool check_canary = false) {
  int8_t *dA = nullptr, *dB = nullptr;
  uint8_t *dR_raw = nullptr;
  constexpr size_t kCanary = 4096;
  size_t r_bytes = size_t(ldr) * size_t(n);
  size_t alloc_r = check_canary ? (r_bytes + 2 * kCanary) : r_bytes;

  CUDA_OK(cudaMalloc(&dA, size_t(m) * size_t(k)));
  CUDA_OK(cudaMalloc(&dB, size_t(k) * size_t(n)));
  CUDA_OK(cudaMalloc(&dR_raw, alloc_r));
  CUDA_OK(cudaMemcpy(dA, hA, size_t(m) * size_t(k), cudaMemcpyHostToDevice));
  CUDA_OK(cudaMemcpy(dB, hB, size_t(k) * size_t(n), cudaMemcpyHostToDevice));
  CUDA_OK(cudaMemset(dR_raw, 0xA5, alloc_r));

  uint8_t *dR = check_canary ? (dR_raw + kCanary) : dR_raw;
  REQUIRE(modgemm(nullptr, cfg, p, m, n, k, dA, dB, dR, ldr) == 0);
  CUDA_OK(cudaDeviceSynchronize());

  std::vector<uint8_t> hR_raw(alloc_r);
  CUDA_OK(cudaMemcpy(hR_raw.data(), dR_raw, alloc_r, cudaMemcpyDeviceToHost));
  const uint8_t *hR = check_canary ? (hR_raw.data() + kCanary) : hR_raw.data();

  if (check_canary) {
    for (size_t i = 0; i < kCanary; ++i) {
      REQUIRE(hR_raw[i] == 0xA5);
      REQUIRE(hR_raw[kCanary + r_bytes + i] == 0xA5);
    }
  }
  for (int64_t j = 0; j < n; ++j) {
    for (int64_t i = 0; i < m; ++i) {
      if (hR[size_t(i + j * ldr)] != expected[size_t(i + j * m)]) {
        fprintf(stderr,
                "MISMATCH tile=%dx%d p=%u (%lld,%lld,%lld) at (%lld,%lld): "
                "got=%u want=%u\n",
                cfg.tile_m, cfg.tile_n, p, (long long)m, (long long)n,
                (long long)k, (long long)i, (long long)j,
                unsigned(hR[size_t(i + j * ldr)]),
                unsigned(expected[size_t(i + j * m)]));
        exit(1);
      }
    }
    for (int64_t i = m; i < ldr; ++i)
      REQUIRE(hR[size_t(i + j * ldr)] == 0xA5);
  }

  CUDA_OK(cudaFree(dA));
  CUDA_OK(cudaFree(dB));
  CUDA_OK(cudaFree(dR_raw));
}

static void test_golden(const std::string &path) {
  const auto &t = *find_basis(16);
  std::ifstream f(path);
  REQUIRE(f.good());
  std::string name;
  int m, k, n, count = 0;
  ModGemmConfig cfg{64, 32, 64, 2, 133120};
  while (f >> name >> m >> k >> n) {
    std::vector<double> a(m * k), b(k * n);
    for (auto *data : {&a, &b})
      for (auto &x : *data) {
        uint64_t v;
        REQUIRE(f >> std::hex >> v);
        x = std::bit_cast<double>(v);
      }
    f >> std::dec;
    std::vector<uint64_t> c(m * n);
    RefDebug dbg;
    REQUIRE(gemm_ref(t, m, n, k, a.data(), m, b.data(), k, c.data(), m, &dbg) ==
            RefStatus::Ok);
    for (int l = 0; l < t.s; ++l) {
      const int8_t *Ap = dbg.xr.data() + size_t(l) * m * k;
      const int8_t *Bp = dbg.yr.data() + size_t(l) * k * n;
      std::vector<uint8_t> want(m * n);
      for (int idx = 0; idx < m * n; ++idx)
        want[idx] = static_cast<uint8_t>(dbg.residues[size_t(l) * m * n + idx]);
      cfg.chunk = int(t.safe_k[l]) / 64 * 64;
      run_and_check(cfg, t.moduli[l], m, n, k, Ap, Bp, want.data(), m);
    }
    size_t skip = size_t(m) + n + m + n + m * k + k * n + m * n + m * n +
                  m * n * t.s + m * n;
    std::string tok;
    for (size_t i = 0; i < skip; ++i)
      REQUIRE(f >> tok);
    ++count;
  }
  REQUIRE(count == 16);
  printf("PASS golden (%d matrices x 16 moduli)\n", count);
}

static void test_tails_and_tiles() {
  const int mns[] = {1, 31, 32, 33, 63, 64, 65, 129};
  const int ks[] = {1, 31, 32, 33, 63, 64, 65, 1000};
  const ModGemmConfig cfgs[] = {
      {32, 32, 64, 2, 128},
      {64, 32, 64, 2, 128},
      {64, 64, 64, 2, 128},
      {128, 64, 64, 2, 128},
      {128, 128, 64, 3, 128},
  };
  std::mt19937 rng(181);
  uint32_t p = 251;
  int r = int((p - 1) / 2);
  std::uniform_int_distribution<int> dist(-r, r);

  // Full grid on 64x32x64 (512 combinations)
  for (int m : mns) {
    for (int n : mns) {
      for (int k : ks) {
        std::vector<int8_t> A(size_t(m) * k), B(size_t(k) * n);
        for (auto &v : A)
          v = int8_t(dist(rng));
        for (auto &v : B)
          v = int8_t(dist(rng));
        auto want = cpu_modgemm(m, n, k, p, A.data(), B.data());
        run_and_check(cfgs[1], p, m, n, k, A.data(), B.data(), want.data(), m);
      }
    }
  }
  // Cross-check all 4 tile configs on representative tail + aligned shapes
  for (const auto &cfg : cfgs) {
    for (int m : {1, 33, 64, 129}) {
      for (int n : {1, 33, 64, 129}) {
        int k = 195;
        std::vector<int8_t> A(size_t(m) * k), B(size_t(k) * n);
        for (auto &v : A)
          v = int8_t(dist(rng));
        for (auto &v : B)
          v = int8_t(dist(rng));
        auto want = cpu_modgemm(m, n, k, p, A.data(), B.data());
        run_and_check(cfg, p, m, n, k, A.data(), B.data(), want.data(), m + 5,
                      true);
      }
    }
  }
  printf("PASS tails (512 shapes) & all 4 tile configs + canary/ldr\n");
}

static void test_extreme_chunk_and_overflow_trap() {
  uint32_t p = 255;
  int chunk = 133120; // floor(2147483647 / 127^2) aligned to 64
  ModGemmConfig cfg{64, 32, 64, 2, chunk};
  for (int64_t k : {int64_t(chunk), int64_t(chunk) + 1, int64_t(2) * chunk - 1,
                    int64_t(2) * chunk}) {
    std::vector<int8_t> A(size_t(1) * k, 127);
    std::vector<int8_t> B(size_t(k) * 2, 127);
    std::fill(B.begin() + k, B.end(), int8_t(-127));
    int64_t pos = (int64_t(127) * 127 * k) % 255;
    int64_t neg = (-int64_t(127) * 127 * k) % 255;
    if (neg < 0)
      neg += 255;
    uint8_t want[2] = {uint8_t(pos), uint8_t(neg)};
    run_and_check(cfg, p, 1, 2, k, A.data(), B.data(), want, 1);
  }
  // Negative test: chunk = 2 * safe_k_aligned must trigger INT32 wraparound!
  {
    int64_t k = int64_t(2) * chunk;
    ModGemmConfig bad_cfg{64, 32, 64, 2, 2 * chunk};
    std::vector<int8_t> A(k, 127), B(k, 127);
    int8_t *dA = nullptr, *dB = nullptr;
    uint8_t *dR = nullptr;
    CUDA_OK(cudaMalloc(&dA, k));
    CUDA_OK(cudaMalloc(&dB, k));
    CUDA_OK(cudaMalloc(&dR, 1));
    CUDA_OK(cudaMemcpy(dA, A.data(), k, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(dB, B.data(), k, cudaMemcpyHostToDevice));
    REQUIRE(modgemm(nullptr, bad_cfg, p, 1, 1, k, dA, dB, dR, 1) == 0);
    CUDA_OK(cudaDeviceSynchronize());
    uint8_t got = 0;
    CUDA_OK(cudaMemcpy(&got, dR, 1, cudaMemcpyDeviceToHost));
    uint8_t truth = uint8_t((int64_t(127) * 127 * k) % 255);
    REQUIRE(got != truth);
    CUDA_OK(cudaFree(dA));
    CUDA_OK(cudaFree(dB));
    CUDA_OK(cudaFree(dR));
  }
  printf("PASS extreme chunk (K up to 266240) & expected-mismatch overflow trap\n");
}

static void test_modgemm_tn_fast_path_and_batched() {
  std::mt19937 rng(188);
  std::uniform_int_distribution<int> dist(-125, 125);
  const auto &t = *find_basis(16);

  // 1. Full 512x512x512 exact check for modgemm_tn (SingleChunk=true, 8 K-tiles steady state)
  {
    int64_t N = 512;
    uint32_t p = 251;
    std::vector<int8_t> A_col(size_t(N) * N), A_row(size_t(N) * N), B_col(size_t(N) * N);
    for (int64_t i = 0; i < N; ++i)
      for (int64_t h = 0; h < N; ++h) {
        int8_t v = int8_t(dist(rng));
        A_col[size_t(i) + size_t(h) * N] = v;
        A_row[size_t(i) * N + size_t(h)] = v;
      }
    for (auto &v : B_col)
      v = int8_t(dist(rng));
    auto want = cpu_modgemm(N, N, N, p, A_col.data(), B_col.data());

    int8_t *dA = nullptr, *dB = nullptr;
    uint8_t *dR = nullptr;
    CUDA_OK(cudaMalloc(&dA, A_row.size()));
    CUDA_OK(cudaMalloc(&dB, B_col.size()));
    CUDA_OK(cudaMalloc(&dR, want.size()));
    CUDA_OK(cudaMemcpy(dA, A_row.data(), A_row.size(), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(dB, B_col.data(), B_col.size(), cudaMemcpyHostToDevice));
    ModGemmConfig cfg_single{128, 128, 64, 3, 133120};
    ModGemmConfig cfg_multi{128, 128, 64, 3, 128};
    REQUIRE(modgemm_tn(nullptr, cfg_single, p, N, N, N, dA, dB, dR, N) == 0);
    CUDA_OK(cudaDeviceSynchronize());
    std::vector<uint8_t> got(want.size());
    CUDA_OK(cudaMemcpy(got.data(), dR, got.size(), cudaMemcpyDeviceToHost));
    REQUIRE(got == want);

    // Also verify MultiChunk path on K=512 (4 chunks of 128)
    CUDA_OK(cudaMemset(dR, 0xA5, want.size()));
    REQUIRE(modgemm_tn(nullptr, cfg_multi, p, N, N, N, dA, dB, dR, N) == 0);
    CUDA_OK(cudaDeviceSynchronize());
    CUDA_OK(cudaMemcpy(got.data(), dR, got.size(), cudaMemcpyDeviceToHost));
    REQUIRE(got == want);

    CUDA_OK(cudaFree(dA));
    CUDA_OK(cudaFree(dB));
    CUDA_OK(cudaFree(dR));
    printf("PASS modgemm_tn 512x512x512 full exact (SingleChunk + MultiChunk)\n");
  }

  // 2. Large fast_path (N = 2048, 4096, 8192) for both modgemm_tn and modgemm_tn_batched (s=16)
  for (int64_t N : {2048LL, 4096LL, 8192LL}) {
    size_t mat = size_t(N) * size_t(N);
    int s = (N == 8192) ? 4 : 16; // keep host RAM reasonable at 8192 while exercising 3D grid
    std::vector<int8_t> hA(size_t(s) * mat), hB(size_t(s) * mat);
    uint32_t h_mod[16];
    int h_chunks[16];
    for (int l = 0; l < s; ++l) {
      h_mod[l] = t.moduli[l];
      h_chunks[l] = int(t.safe_k[l]) / 64 * 64;
      int r = int((h_mod[l] - 1) / 2);
      std::uniform_int_distribution<int> d_l(-r, r);
      size_t off = size_t(l) * mat;
      for (size_t idx = 0; idx < mat; ++idx) {
        hA[off + idx] = int8_t(d_l(rng));
        hB[off + idx] = int8_t(d_l(rng));
      }
    }
    int8_t *dA = nullptr, *dB = nullptr;
    uint8_t *dR = nullptr;
    CUDA_OK(cudaMalloc(&dA, hA.size()));
    CUDA_OK(cudaMalloc(&dB, hB.size()));
    CUDA_OK(cudaMalloc(&dR, size_t(s) * mat));
    CUDA_OK(cudaMemcpy(dA, hA.data(), hA.size(), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(dB, hB.data(), hB.size(), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemset(dR, 0xA5, size_t(s) * mat));

    ModGemmConfig cfg{128, 128, 64, 3, h_chunks[0]};
    REQUIRE(modgemm_tn_batched(nullptr, s, h_mod, h_chunks, N, N, N, dA, dB, dR,
                               N) == 0);
    CUDA_OK(cudaDeviceSynchronize());

    std::vector<uint8_t> hR(size_t(s) * mat);
    CUDA_OK(cudaMemcpy(hR.data(), dR, hR.size(), cudaMemcpyDeviceToHost));

    // Spot-check 256 deterministic coordinates across all s moduli (including tile boundaries & corners)
    for (int l = 0; l < s; ++l) {
      uint32_t p = h_mod[l];
      const int8_t *Ap = hA.data() + size_t(l) * mat;
      const int8_t *Bp = hB.data() + size_t(l) * mat;
      const uint8_t *Rp = hR.data() + size_t(l) * mat;
      for (int c = 0; c < 256; ++c) {
        int64_t i = (c == 0) ? 0 : (c == 1) ? N - 1 : ((c * 131 + l * 17) % N);
        int64_t j = (c == 0) ? 0 : (c == 1) ? N - 1 : ((c * 257 + l * 31) % N);
        int64_t acc = 0;
        for (int64_t h = 0; h < N; ++h)
          acc += int64_t(Ap[size_t(i) * N + h]) * int64_t(Bp[size_t(h) + size_t(j) * N]);
        int64_t r = acc % int64_t(p);
        if (r < 0)
          r += int64_t(p);
        uint8_t want = static_cast<uint8_t>(r);
        uint8_t got = Rp[size_t(i) + size_t(j) * N];
        if (got != want) {
          fprintf(stderr,
                  "FAST_PATH MISMATCH N=%lld mod_idx=%d p=%u (%lld,%lld): got=%u want=%u\n",
                  (long long)N, l, p, (long long)i, (long long)j, unsigned(got), unsigned(want));
          exit(1);
        }
      }
    }

    // Also verify single-mod modgemm_tn matches slice 0 bit-for-bit across the entire NxN matrix
    uint8_t *dR0 = nullptr;
    CUDA_OK(cudaMalloc(&dR0, mat));
    CUDA_OK(cudaMemset(dR0, 0xA5, mat));
    REQUIRE(modgemm_tn(nullptr, cfg, h_mod[0], N, N, N, dA, dB, dR0, N) == 0);
    CUDA_OK(cudaDeviceSynchronize());
    std::vector<uint8_t> hR0(mat);
    CUDA_OK(cudaMemcpy(hR0.data(), dR0, mat, cudaMemcpyDeviceToHost));
    REQUIRE(std::memcmp(hR0.data(), hR.data(), mat) == 0);

    CUDA_OK(cudaFree(dR0));
    CUDA_OK(cudaFree(dA));
    CUDA_OK(cudaFree(dB));
    CUDA_OK(cudaFree(dR));
    printf("PASS modgemm_tn + modgemm_tn_batched fast_path N=%lld (s=%d, 256x%d exact + full single-vs-batched memcmp)\n",
           (long long)N, s, s);
  }
}

int main(int argc, char **argv) {
  if (argc >= 2 && std::strcmp(argv[1], "--memcheck") == 0) {
    ModGemmConfig cfg{64, 32, 64, 2, 128};
    std::mt19937 rng(186);
    std::uniform_int_distribution<int> dist(-125, 125);
    int m = 65, n = 65, k = 65;
    std::vector<int8_t> A(m * k), B(k * n);
    for (auto &v : A)
      v = int8_t(dist(rng));
    for (auto &v : B)
      v = int8_t(dist(rng));
    auto want = cpu_modgemm(m, n, k, 251, A.data(), B.data());
    run_and_check(cfg, 251, m, n, k, A.data(), B.data(), want.data(), m + 5,
                  true);
    // Also memcheck modgemm_tn_batched on both fast_path (256x256x256) and tail (135x135x195)
    for (int sz : {135, 256}) {
      int s = 4;
      size_t mat = size_t(sz) * size_t(sz);
      std::vector<int8_t> hA(s * mat, 3), hB(s * mat, -5);
      uint32_t h_mod[4] = {255, 253, 251, 247};
      int h_chunks[4] = {128, 128, 128, 128};
      int8_t *dA = nullptr, *dB = nullptr;
      uint8_t *dR = nullptr;
      CUDA_OK(cudaMalloc(&dA, hA.size()));
      CUDA_OK(cudaMalloc(&dB, hB.size()));
      CUDA_OK(cudaMalloc(&dR, s * mat));
      CUDA_OK(cudaMemcpy(dA, hA.data(), hA.size(), cudaMemcpyHostToDevice));
      CUDA_OK(cudaMemcpy(dB, hB.data(), hB.size(), cudaMemcpyHostToDevice));
      REQUIRE(modgemm_tn_batched(nullptr, s, h_mod, h_chunks, sz, sz, sz, dA,
                                 dB, dR, sz) == 0);
      CUDA_OK(cudaDeviceSynchronize());
      CUDA_OK(cudaFree(dA));
      CUDA_OK(cudaFree(dB));
      CUDA_OK(cudaFree(dR));
    }
    printf("PASS memcheck 65x65x65 + modgemm_tn_batched (135 & 256)\n");
    return 0;
  }
  std::string golden = argc >= 2
                           ? argv[1]
                           : "tests/integer_oracle/golden/gemm_cases/matrices.txt";
  test_golden(golden);
  test_tails_and_tiles();
  test_extreme_chunk_and_overflow_trap();
  // Verify modgemm_tn (K-major A x K-major B -> ColMajor R) bit-exact vs CPU
  {
    std::mt19937 rng(187);
    std::uniform_int_distribution<int> dist(-125, 125);
    ModGemmConfig cfg{128, 128, 64, 3, 128};
    for (int m : {1, 33, 128, 135}) {
      for (int n : {1, 33, 128, 135}) {
        int k = 195;
        std::vector<int8_t> A_col(size_t(m) * k), A_row(size_t(m) * k),
            B_col(size_t(k) * n);
        for (int i = 0; i < m; ++i)
          for (int h = 0; h < k; ++h) {
            int8_t v = int8_t(dist(rng));
            A_col[size_t(i) + size_t(h) * m] = v;
            A_row[size_t(i) * k + size_t(h)] = v;
          }
        for (auto &v : B_col)
          v = int8_t(dist(rng));
        auto want = cpu_modgemm(m, n, k, 251, A_col.data(), B_col.data());
        int8_t *dA = nullptr, *dB = nullptr;
        uint8_t *dR = nullptr;
        CUDA_OK(cudaMalloc(&dA, A_row.size()));
        CUDA_OK(cudaMalloc(&dB, B_col.size()));
        CUDA_OK(cudaMalloc(&dR, want.size()));
        CUDA_OK(cudaMemcpy(dA, A_row.data(), A_row.size(), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(dB, B_col.data(), B_col.size(), cudaMemcpyHostToDevice));
        REQUIRE(modgemm_tn(nullptr, cfg, 251, m, n, k, dA, dB, dR, m) == 0);
        CUDA_OK(cudaDeviceSynchronize());
        std::vector<uint8_t> got(want.size());
        CUDA_OK(cudaMemcpy(got.data(), dR, got.size(), cudaMemcpyDeviceToHost));
        REQUIRE(got == want);
        CUDA_OK(cudaFree(dA));
        CUDA_OK(cudaFree(dB));
        CUDA_OK(cudaFree(dR));
      }
    }
    printf("PASS modgemm_tn (16 tail+aligned shapes, multi-chunk K=195)\n");
  }
  test_modgemm_tn_fast_path_and_batched();
  printf("ALL TASK 10 TESTS PASSED\n");
  return 0;
}
