#include "arithmetic/quantize/quantize.h"
#include "arithmetic/reference/gemm_ref.h"
#include "arithmetic/rns/residue.h"
#include "kernels/sm120/encode/encode.h"
#include <bit>
#include <chrono>
#include <cmath>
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

struct CpuRef {
  std::vector<int32_t> exp;
  std::vector<uint8_t> exact;
  uint32_t umax[4]{};
  uint32_t flags = 0;
  std::vector<int8_t> planes;
};

static CpuRef cpu_scan_encode(int which, const residuum::basis::Table &t,
                              int64_t rows, int64_t cols, const double *X,
                              int64_t ld, int q) {
  CpuRef ref;
  int64_t count = which == 0 ? rows : cols;
  int64_t len = which == 0 ? cols : rows;
  ref.exp.resize(count);
  ref.exact.resize(count);
  for (int64_t v = 0; v < count; ++v) {
    VecStats st{};
    for (int64_t h = 0; h < len; ++h) {
      int64_t idx = which == 0 ? (v + h * ld) : (h + v * ld);
      uint64_t b = std::bit_cast<uint64_t>(X[idx]);
      if (classify(b) >= FpClass::Inf)
        ref.flags |= 1u;
      else
        stats_accumulate(st, b);
    }
    bool ex = false;
    ref.exp[v] = scale_exponent(st, q, &ex);
    ref.exact[v] = ex ? 1u : 0u;
  }
  if (!ref.flags) {
    int64_t plane_stride = rows * cols;
    ref.planes.resize(plane_stride * t.s);
    for (int64_t c = 0; c < cols; ++c) {
      for (int64_t r = 0; r < rows; ++r) {
        uint64_t b = std::bit_cast<uint64_t>(X[r + c * ld]);
        int32_t a = ref.exp[which == 0 ? r : c];
        uint32_t limbs[4]{};
        bool neg = quantize_one(b, a, limbs, 4);
        if (compare(limbs, ref.umax, 4) > 0)
          std::memcpy(ref.umax, limbs, sizeof(ref.umax));
        int64_t off = c * rows + r;
        for (int l = 0; l < t.s; ++l)
          ref.planes[int64_t(l) * plane_stride + off] =
              residue_centered(limbs, 4, neg, t.moduli[l]);
      }
    }
  }
  return ref;
}

static void check_gpu_vs_cpu(int which, const residuum::basis::Table &t,
                             int64_t rows, int64_t cols, const double *hX,
                             int64_t ld, int q, bool expect_nonfinite = false) {
  CpuRef ref = cpu_scan_encode(which, t, rows, cols, hX, ld, q);
  REQUIRE((ref.flags != 0) == expect_nonfinite);

  int64_t count = which == 0 ? rows : cols;
  size_t x_bytes = size_t(ld) * size_t(cols) * sizeof(double);
  size_t p_bytes = size_t(rows) * size_t(cols) * size_t(t.s);

  double *dX = nullptr;
  int32_t *d_exp = nullptr;
  uint8_t *d_exact = nullptr;
  uint32_t *d_umax = nullptr, *d_flags = nullptr;
  int8_t *d_planes = nullptr;

  CUDA_OK(cudaMalloc(&dX, x_bytes));
  CUDA_OK(cudaMalloc(&d_exp, count * sizeof(int32_t)));
  CUDA_OK(cudaMalloc(&d_exact, count * sizeof(uint8_t)));
  CUDA_OK(cudaMalloc(&d_umax, 4 * sizeof(uint32_t)));
  CUDA_OK(cudaMalloc(&d_flags, sizeof(uint32_t)));
  if (!expect_nonfinite)
    CUDA_OK(cudaMalloc(&d_planes, p_bytes));

  CUDA_OK(cudaMemcpy(dX, hX, x_bytes, cudaMemcpyHostToDevice));
  ScanResult sr{d_exp, d_exact, d_umax, d_flags};
  REQUIRE(scan_matrix(nullptr, which, rows, cols, dX, ld, q, sr) == 0);
  if (!expect_nonfinite)
    REQUIRE(encode_matrix(nullptr, which, t, rows, cols, dX, ld, d_exp,
                          d_planes) == 0);
  CUDA_OK(cudaDeviceSynchronize());

  uint32_t h_flags = 0, h_umax[4]{};
  std::vector<int32_t> h_exp(count);
  std::vector<uint8_t> h_exact(count);
  CUDA_OK(cudaMemcpy(&h_flags, d_flags, sizeof(uint32_t),
                     cudaMemcpyDeviceToHost));
  REQUIRE(h_flags == ref.flags);

  if (!expect_nonfinite) {
    CUDA_OK(cudaMemcpy(h_exp.data(), d_exp, count * sizeof(int32_t),
                       cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(h_exact.data(), d_exact, count * sizeof(uint8_t),
                       cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(h_umax, d_umax, 4 * sizeof(uint32_t),
                       cudaMemcpyDeviceToHost));
    std::vector<int8_t> h_planes(p_bytes);
    CUDA_OK(cudaMemcpy(h_planes.data(), d_planes, p_bytes,
                       cudaMemcpyDeviceToHost));

    REQUIRE(h_exp == ref.exp);
    REQUIRE(h_exact == ref.exact);
    REQUIRE(std::memcmp(h_umax, ref.umax, sizeof(h_umax)) == 0);
    REQUIRE(h_planes == ref.planes);
    CUDA_OK(cudaFree(d_planes));
  }

  CUDA_OK(cudaFree(dX));
  CUDA_OK(cudaFree(d_exp));
  CUDA_OK(cudaFree(d_exact));
  CUDA_OK(cudaFree(d_umax));
  CUDA_OK(cudaFree(d_flags));
}

static void test_golden(const std::string &path) {
  const auto &t = *find_basis(16);
  std::ifstream f(path);
  REQUIRE(f.good());
  std::string name;
  int m, k, n, count = 0;
  while (f >> name >> m >> k >> n) {
    std::vector<double> a(m * k), b(k * n);
    for (auto *data : {&a, &b})
      for (auto &x : *data) {
        uint64_t v;
        REQUIRE(f >> std::hex >> v);
        x = std::bit_cast<double>(v);
      }
    f >> std::dec;
    // Skip rest of golden case tokens by checking against gemm_ref directly
    std::vector<uint64_t> c(m * n);
    RefDebug dbg;
    REQUIRE(gemm_ref(t, m, n, k, a.data(), m, b.data(), k, c.data(), m, &dbg) ==
            RefStatus::Ok);
    auto q = plan_bits(t, k);
    REQUIRE(q.ok);
    check_gpu_vs_cpu(0, t, m, k, a.data(), m, q.qa);
    check_gpu_vs_cpu(1, t, k, n, b.data(), k, q.qb);

    // Also verify directly against gemm_ref's RefDebug (d.a, d.b, d.xr, d.yr)
    CpuRef ra = cpu_scan_encode(0, t, m, k, a.data(), m, q.qa);
    CpuRef rb = cpu_scan_encode(1, t, k, n, b.data(), k, q.qb);
    REQUIRE(ra.exp == dbg.a && rb.exp == dbg.b);
    REQUIRE(ra.planes == dbg.xr && rb.planes == dbg.yr);

    // Consume remaining integers in golden file to advance to next matrix
    size_t skip = size_t(m) + n + m + n + m * k + k * n + m * n + m * n +
                  m * n * t.s + m * n;
    std::string tok;
    for (size_t i = 0; i < skip; ++i)
      REQUIRE(f >> tok);
    ++count;
  }
  REQUIRE(count == 16);
  printf("PASS golden (%d matrices x A/B)\n", count);
}

static void test_shapes() {
  const auto &t = *find_basis(16);
  const int dims[] = {1, 2, 31, 32, 33, 255, 256, 257};
  std::mt19937_64 rng(181);
  std::uniform_real_distribution<double> dist(-1.0, 1.0);
  for (int m : dims) {
    for (int k : dims) {
      std::vector<double> x(m * k);
      for (auto &v : x)
        v = dist(rng);
      check_gpu_vs_cpu(0, t, m, k, x.data(), m, 56);
      check_gpu_vs_cpu(1, t, m, k, x.data(), m, 56);
    }
  }
  printf("PASS shapes (64 combinations x which=0,1)\n");
}

static void test_padding_and_nonfinite() {
  const auto &t = *find_basis(16);
  std::mt19937_64 rng(182);
  std::uniform_real_distribution<double> dist(-1.0, 1.0);
  int64_t rows = 137, cols = 149, ld = rows + 3;
  std::vector<double> x(ld * cols, NAN);
  for (int64_t c = 0; c < cols; ++c)
    for (int64_t r = 0; r < rows; ++r)
      x[r + c * ld] = dist(rng);
  check_gpu_vs_cpu(0, t, rows, cols, x.data(), ld, 56, false);
  check_gpu_vs_cpu(1, t, rows, cols, x.data(), ld, 56, false);

  // 1024x1024 with single NaN / +Inf / -Inf
  int64_t N = 1024;
  std::vector<double> big(N * N, 1.0);
  for (double bad : {double(NAN), double(INFINITY), -double(INFINITY)}) {
    big[513 + 777 * N] = bad;
    check_gpu_vs_cpu(0, t, N, N, big.data(), N, 56, true);
    check_gpu_vs_cpu(1, t, N, N, big.data(), N, 56, true);
    big[513 + 777 * N] = 1.0;
  }
  printf("PASS padding_nan & 1024x1024 nonfinite\n");
}

static void test_review_focus_and_wide_q() {
  const auto &t16 = *find_basis(16);
  const auto &t24 = *find_basis(24);
  // RF1: |X| = 2^q at q=52
  {
    std::vector<double> x = {2.0 - std::ldexp(1.0, -52), std::ldexp(1.0, -100),
                             -(2.0 - std::ldexp(1.0, -52)), 0.0};
    check_gpu_vs_cpu(0, t16, 2, 2, x.data(), 2, 52);
    check_gpu_vs_cpu(1, t16, 2, 2, x.data(), 2, 52);
  }
  // RF5: all-zero row/col and -0.0
  {
    std::vector<double> x = {0.0, -0.0, 0.0, -0.0, 1.5, -0.0, 0.0, -2.5, 0.0};
    check_gpu_vs_cpu(0, t16, 3, 3, x.data(), 3, 56);
    check_gpu_vs_cpu(1, t16, 3, 3, x.data(), 3, 56);
  }
  // RF6: subnormals
  {
    std::vector<double> x(16);
    for (int i = 0; i < 16; ++i)
      x[i] = std::bit_cast<double>((i & 1 ? (1ull << 63) : 0ull) |
                                   uint64_t(i + 1));
    check_gpu_vs_cpu(0, t16, 4, 4, x.data(), 4, 56);
    check_gpu_vs_cpu(1, t16, 4, 4, x.data(), 4, 56);
  }
  // RF8: wide exponent span > q
  {
    std::vector<double> x = {std::ldexp(1.0, 100), std::ldexp(1.0, -100),
                             std::ldexp(1.0, 0), std::ldexp(1.0, -50)};
    check_gpu_vs_cpu(0, t16, 2, 2, x.data(), 2, 56);
    check_gpu_vs_cpu(1, t16, 2, 2, x.data(), 2, 56);
  }
  // q = 80 > 64 (exercises 128-bit umax kernel with s=24)
  {
    std::mt19937_64 rng(183);
    std::normal_distribution<double> nd(0.0, 1.0);
    std::vector<double> x(64 * 64);
    for (auto &v : x)
      v = nd(rng) * std::exp(4.0 * nd(rng));
    check_gpu_vs_cpu(0, t24, 64, 64, x.data(), 64, 80);
    check_gpu_vs_cpu(1, t24, 64, 64, x.data(), 64, 80);
  }
  printf("PASS review_focus (RF1/5/6/8) & q=80 128-bit umax\n");
}

static void test_large_phi4() {
  const auto &t = *find_basis(16);
  std::mt19937_64 rng(184);
  std::uniform_real_distribution<double> u(-0.5, 0.5);
  std::normal_distribution<double> nd(0.0, 1.0);
  int64_t N = 2048;
  std::vector<double> x(N * N);
  for (auto &v : x)
    v = u(rng) * std::exp(4.0 * nd(rng));
  auto t0 = std::chrono::steady_clock::now();
  check_gpu_vs_cpu(0, t, N, N, x.data(), N, 56);
  check_gpu_vs_cpu(1, t, N, N, x.data(), N, 56);
  double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  printf("PASS 2048x2048 phi=4 (both which=0,1 in %.2fs)\n", sec);
}

int main(int argc, char **argv) {
  if (argc >= 2 && std::strcmp(argv[1], "--memcheck") == 0) {
    const auto &t = *find_basis(16);
    std::mt19937_64 rng(185);
    std::uniform_real_distribution<double> dist(-1.0, 1.0);
    int64_t m = 257, k = 255;
    std::vector<double> x(m * k);
    for (auto &v : x)
      v = dist(rng);
    check_gpu_vs_cpu(0, t, m, k, x.data(), m, 56);
    check_gpu_vs_cpu(1, t, m, k, x.data(), m, 56);
    printf("PASS memcheck 257x255\n");
    return 0;
  }
  std::string golden = argc >= 2
                           ? argv[1]
                           : "tests/integer_oracle/golden/gemm_cases/matrices.txt";
  test_golden(golden);
  test_shapes();
  test_padding_and_nonfinite();
  test_review_focus_and_wide_q();
  test_large_phi4();
  printf("ALL TASK 9 TESTS PASSED\n");
  return 0;
}
