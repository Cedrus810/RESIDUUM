#include "blas/gemm/dgemm_m1.h"
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <fstream>
#include <random>
#include <string>
#include <vector>

using namespace residuum::blas;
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

#define CUBLAS_OK(call)                                                        \
  do {                                                                         \
    cublasStatus_t st = (call);                                                \
    if (st != CUBLAS_STATUS_SUCCESS) {                                         \
      fprintf(stderr, "CUBLAS FAIL %s:%d %s: %d\n", __FILE__, __LINE__, #call, \
              int(st));                                                        \
      exit(3);                                                                 \
    }                                                                          \
  } while (0)

enum class Dist { Uniform, Normal, Phi2, Phi4, Subnormal, NearOverflow };

static const char *dist_name(Dist d) {
  switch (d) {
  case Dist::Uniform:      return "uniform";
  case Dist::Normal:       return "normal";
  case Dist::Phi2:         return "phi2";
  case Dist::Phi4:         return "phi4";
  case Dist::Subnormal:    return "subnormal";
  case Dist::NearOverflow: return "near_overflow";
  }
  return "?";
}

static void fill_matrix(std::vector<double> &M, Dist d, uint64_t seed) {
  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  std::normal_distribution<double> nd(0.0, 1.0);
  for (auto &v : M) {
    switch (d) {
    case Dist::Uniform:      v = u(rng); break;
    case Dist::Normal:       v = nd(rng); break;
    case Dist::Phi2:         v = (u(rng) * 0.5) * std::exp(2.0 * nd(rng)); break;
    case Dist::Phi4:         v = (u(rng) * 0.5) * std::exp(4.0 * nd(rng)); break;
    case Dist::Subnormal:    v = std::ldexp(u(rng), -530); break;
    case Dist::NearOverflow: v = std::ldexp(u(rng), 500); break;
    }
  }
}

// Dump 64x64 = 4096 sampled points (A_sub[64, N], B_sub[N, 64], C_nat[64,64],
// C_emu[64,64], C_v0[64,64]) in raw IEEE-754 binary64 for exact_gemm_bits check.
static void dump_4096_sample(const std::string &dir, int64_t N, Dist d,
                             const std::vector<double> &hA,
                             const std::vector<double> &hB,
                             const std::vector<double> &c_nat,
                             const std::vector<double> &c_emu,
                             const std::vector<double> &c_v0) {
  constexpr int64_t S = 64;
  std::vector<int64_t> rows(S), cols(S);
  for (int64_t r = 0; r < S; ++r) {
    rows[r] = (r == 0) ? 0 : (r == S - 1) ? N - 1 : ((r * (N - 1)) / (S - 1));
    cols[r] = (r == 0) ? 0 : (r == S - 1) ? N - 1 : ((r * (N - 1)) / (S - 1));
  }
  std::vector<double> A_sub(S * N), B_sub(N * S);
  std::vector<double> Cn(S * S), Ce(S * S), Cv(S * S);
  // Row-major A_sub[r, k] = hA[rows[r] + k * N]
  for (int64_t r = 0; r < S; ++r)
    for (int64_t k = 0; k < N; ++k)
      A_sub[r * N + k] = hA[rows[r] + k * N];
  // Row-major B_sub[k, c] = hB[k + cols[c] * N]
  for (int64_t k = 0; k < N; ++k)
    for (int64_t c = 0; c < S; ++c)
      B_sub[k * S + c] = hB[k + cols[c] * N];
  // Row-major C_sub[r, c] = C[rows[r] + cols[c] * N]
  for (int64_t r = 0; r < S; ++r)
    for (int64_t c = 0; c < S; ++c) {
      size_t idx = size_t(rows[r] + cols[c] * N);
      Cn[r * S + c] = c_nat[idx];
      Ce[r * S + c] = c_emu[idx];
      Cv[r * S + c] = c_v0[idx];
    }

  std::string path = dir + "/sample_" + std::to_string(N) + "_" + dist_name(d) + ".bin";
  std::ofstream out(path, std::ios::binary);
  REQUIRE(out.good());
  int64_t hdr[2] = {N, S};
  out.write(reinterpret_cast<const char *>(hdr), sizeof(hdr));
  out.write(reinterpret_cast<const char *>(A_sub.data()), A_sub.size() * sizeof(double));
  out.write(reinterpret_cast<const char *>(B_sub.data()), B_sub.size() * sizeof(double));
  out.write(reinterpret_cast<const char *>(Cn.data()), Cn.size() * sizeof(double));
  out.write(reinterpret_cast<const char *>(Ce.data()), Ce.size() * sizeof(double));
  out.write(reinterpret_cast<const char *>(Cv.data()), Cv.size() * sizeof(double));
  out.close();
  printf("DUMPED %s (64x64=4096 points, K=%lld)\n", path.c_str(), (long long)N);
  fflush(stdout);
}

int main(int argc, char **argv) {
  std::string dump_dir = (argc >= 2) ? argv[1] : "/tmp/residuum_abook_samples";

  cublasHandle_t h_nat, h_emu;
  CUBLAS_OK(cublasCreate(&h_nat));
  CUBLAS_OK(cublasSetMathMode(h_nat, CUBLAS_DEFAULT_MATH));
  CUBLAS_OK(cublasCreate(&h_emu));
  CUBLAS_OK(cublasSetMathMode(h_emu, CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH));
  CUBLAS_OK(cublasSetEmulationStrategy(h_emu, CUBLAS_EMULATION_STRATEGY_EAGER));

  M1Workspace ws;
  M1Plan plan_v0{M1Variant::V0, 16, {128, 128, 64, 3, 0}, 0, 0};
  M1Plan plan_v1{M1Variant::V1, 16, {64, 32, 64, 3, 0}, 0, 0};

  // 1. A-book 512^3 multi-distribution: V0 vs V1 full memcmp + 4096-point dump
  {
    int64_t N = 512;
    size_t elems = size_t(N) * size_t(N);
    std::vector<double> hA(elems), hB(elems), c_v0(elems), c_v1(elems),
        c_nat(elems), c_emu(elems);
    double *dA = nullptr, *dB = nullptr, *dC = nullptr;
    CUDA_OK(cudaMalloc(&dA, elems * sizeof(double)));
    CUDA_OK(cudaMalloc(&dB, elems * sizeof(double)));
    CUDA_OK(cudaMalloc(&dC, elems * sizeof(double)));
    double alpha = 1.0, beta = 0.0;

    for (Dist d : {Dist::Uniform, Dist::Normal, Dist::Phi2, Dist::Phi4,
                   Dist::Subnormal, Dist::NearOverflow}) {
      fill_matrix(hA, d, 51200 + uint64_t(d) * 2);
      fill_matrix(hB, d, 51201 + uint64_t(d) * 2);
      CUDA_OK(cudaMemcpy(dA, hA.data(), elems * sizeof(double), cudaMemcpyHostToDevice));
      CUDA_OK(cudaMemcpy(dB, hB.data(), elems * sizeof(double), cudaMemcpyHostToDevice));

      REQUIRE(dgemm_m1(nullptr, plan_v0, N, N, N, dA, N, dB, N, dC, N, nullptr, &ws) == 0);
      CUDA_OK(cudaMemcpy(c_v0.data(), dC, elems * sizeof(double), cudaMemcpyDeviceToHost));

      REQUIRE(dgemm_m1(nullptr, plan_v1, N, N, N, dA, N, dB, N, dC, N, nullptr, &ws) == 0);
      CUDA_OK(cudaMemcpy(c_v1.data(), dC, elems * sizeof(double), cudaMemcpyDeviceToHost));

      REQUIRE(std::memcmp(c_v0.data(), c_v1.data(), elems * sizeof(double)) == 0);
      printf("PASS 512^3 %-13s V0 vs V1 full memcmp (262144/262144 bit-exact)\n", dist_name(d));

      if (d == Dist::Uniform || d == Dist::Normal || d == Dist::Phi2 || d == Dist::Phi4) {
        CUBLAS_OK(cublasDgemm(h_nat, CUBLAS_OP_N, CUBLAS_OP_N, int(N), int(N), int(N),
                              &alpha, dA, int(N), dB, int(N), &beta, dC, int(N)));
        CUDA_OK(cudaMemcpy(c_nat.data(), dC, elems * sizeof(double), cudaMemcpyDeviceToHost));
        CUBLAS_OK(cublasDgemm(h_emu, CUBLAS_OP_N, CUBLAS_OP_N, int(N), int(N), int(N),
                              &alpha, dA, int(N), dB, int(N), &beta, dC, int(N)));
        CUDA_OK(cudaMemcpy(c_emu.data(), dC, elems * sizeof(double), cudaMemcpyDeviceToHost));
        dump_4096_sample(dump_dir, N, d, hA, hB, c_nat, c_emu, c_v0);
      }
    }
    CUDA_OK(cudaFree(dA));
    CUDA_OK(cudaFree(dB));
    CUDA_OK(cudaFree(dC));
  }

  // 2. A-book 2048^3 V1 vs V0 full memcmp + 2048/4096/8192 fast_path 4096-point dumps
  for (int64_t N : {2048LL, 4096LL, 8192LL}) {
    size_t elems = size_t(N) * size_t(N);
    std::vector<double> hA(elems), hB(elems), c_v0(elems), c_nat(elems), c_emu(elems);
    double *dA = nullptr, *dB = nullptr, *dC = nullptr;
    CUDA_OK(cudaMalloc(&dA, elems * sizeof(double)));
    CUDA_OK(cudaMalloc(&dB, elems * sizeof(double)));
    CUDA_OK(cudaMalloc(&dC, elems * sizeof(double)));
    double alpha = 1.0, beta = 0.0;

    std::vector<Dist> dists = (N == 2048)
                                  ? std::vector<Dist>{Dist::Uniform, Dist::Normal, Dist::Phi2, Dist::Phi4}
                                  : std::vector<Dist>{Dist::Uniform, Dist::Phi4};
    for (Dist d : dists) {
      fill_matrix(hA, d, uint64_t(N) * 100 + uint64_t(d) * 2);
      fill_matrix(hB, d, uint64_t(N) * 100 + uint64_t(d) * 2 + 1);
      CUDA_OK(cudaMemcpy(dA, hA.data(), elems * sizeof(double), cudaMemcpyHostToDevice));
      CUDA_OK(cudaMemcpy(dB, hB.data(), elems * sizeof(double), cudaMemcpyHostToDevice));

      REQUIRE(dgemm_m1(nullptr, plan_v0, N, N, N, dA, N, dB, N, dC, N, nullptr, &ws) == 0);
      CUDA_OK(cudaMemcpy(c_v0.data(), dC, elems * sizeof(double), cudaMemcpyDeviceToHost));

      if (N == 2048 && (d == Dist::Uniform || d == Dist::Phi4)) {
        std::vector<double> c_v1(elems);
        REQUIRE(dgemm_m1(nullptr, plan_v1, N, N, N, dA, N, dB, N, dC, N, nullptr, &ws) == 0);
        CUDA_OK(cudaMemcpy(c_v1.data(), dC, elems * sizeof(double), cudaMemcpyDeviceToHost));
        REQUIRE(std::memcmp(c_v0.data(), c_v1.data(), elems * sizeof(double)) == 0);
        printf("PASS 2048^3 %-7s V0 vs V1 full memcmp (4194304/4194304 bit-exact)\n", dist_name(d));
      }

      CUBLAS_OK(cublasDgemm(h_nat, CUBLAS_OP_N, CUBLAS_OP_N, int(N), int(N), int(N),
                            &alpha, dA, int(N), dB, int(N), &beta, dC, int(N)));
      CUDA_OK(cudaMemcpy(c_nat.data(), dC, elems * sizeof(double), cudaMemcpyDeviceToHost));

      CUBLAS_OK(cublasDgemm(h_emu, CUBLAS_OP_N, CUBLAS_OP_N, int(N), int(N), int(N),
                            &alpha, dA, int(N), dB, int(N), &beta, dC, int(N)));
      CUDA_OK(cudaMemcpy(c_emu.data(), dC, elems * sizeof(double), cudaMemcpyDeviceToHost));

      dump_4096_sample(dump_dir, N, d, hA, hB, c_nat, c_emu, c_v0);
    }
    CUDA_OK(cudaFree(dA));
    CUDA_OK(cudaFree(dB));
    CUDA_OK(cudaFree(dC));
  }

  CUBLAS_OK(cublasDestroy(h_nat));
  CUBLAS_OK(cublasDestroy(h_emu));
  printf("ALL A-BOOK GPU CHECKS & 4096-POINT DUMPS PASSED\n");
  return 0;
}
