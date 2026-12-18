#include "blas/gemm/dgemm_m1.h"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <random>
#include <vector>

using namespace residuum::blas;
using namespace residuum::sm120;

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

static uint64_t ulp_dist(double a, double b) {
  auto key = [](double x) {
    uint64_t bits = std::bit_cast<uint64_t>(x);
    constexpr uint64_t sign = 1ull << 63;
    return (bits & sign) ? sign - (bits & (sign - 1)) : sign + bits;
  };
  uint64_t ka = key(a), kb = key(b);
  return ka >= kb ? ka - kb : kb - ka;
}

template <typename Fn>
static double median_tflops(int64_t N, int reps, Fn &&fn) {
  cudaEvent_t start, stop;
  CUDA_OK(cudaEventCreate(&start));
  CUDA_OK(cudaEventCreate(&stop));
  for (int w = 0; w < 2; ++w)
    fn();
  CUDA_OK(cudaDeviceSynchronize());
  std::vector<double> tf;
  for (int r = 0; r < reps; ++r) {
    CUDA_OK(cudaEventRecord(start));
    fn();
    CUDA_OK(cudaEventRecord(stop));
    CUDA_OK(cudaEventSynchronize(stop));
    float ms = 0;
    CUDA_OK(cudaEventElapsedTime(&ms, start, stop));
    tf.push_back(2.0 * double(N) * double(N) * double(N) / (double(ms) * 1e9));
  }
  CUDA_OK(cudaEventDestroy(start));
  CUDA_OK(cudaEventDestroy(stop));
  std::sort(tf.begin(), tf.end());
  return 0.5 * (tf[reps / 2 - 1] + tf[reps / 2]);
}

// Check apples-to-apples accuracy of cuBLAS-Emu vs RESIDUUM V0-TN (s=16) against
// 80-bit extended precision (long double) on 256 sampled outputs at N=1024.
static void accuracy_check(cublasHandle_t h_nat, cublasHandle_t h_emu,
                           M1Workspace &ws) {
  int64_t N = 1024;
  size_t elems = size_t(N) * size_t(N);
  std::vector<double> hA(elems), hB(elems), c_nat(elems), c_emu(elems),
      c_v0(elems);
  double *dA = nullptr, *dB = nullptr, *dC = nullptr;
  CUDA_OK(cudaMalloc(&dA, elems * sizeof(double)));
  CUDA_OK(cudaMalloc(&dB, elems * sizeof(double)));
  CUDA_OK(cudaMalloc(&dC, elems * sizeof(double)));

  const char *dists[] = {"uniform", "phi=2", "phi=4"};
  for (int d = 0; d < 3; ++d) {
    std::mt19937_64 rng(181 + d);
    std::uniform_real_distribution<double> u(-1.0, 1.0);
    std::normal_distribution<double> nd(0.0, 1.0);
    for (size_t i = 0; i < elems; ++i) {
      if (d == 0) {
        hA[i] = u(rng);
        hB[i] = u(rng);
      } else {
        double phi = (d == 1) ? 2.0 : 4.0;
        hA[i] = (u(rng) * 0.5) * std::exp(phi * nd(rng));
        hB[i] = (u(rng) * 0.5) * std::exp(phi * nd(rng));
      }
    }
    CUDA_OK(cudaMemcpy(dA, hA.data(), elems * sizeof(double),
                       cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(dB, hB.data(), elems * sizeof(double),
                       cudaMemcpyHostToDevice));
    double alpha = 1.0, beta = 0.0;
    CUBLAS_OK(cublasDgemm(h_nat, CUBLAS_OP_N, CUBLAS_OP_N, int(N), int(N),
                          int(N), &alpha, dA, int(N), dB, int(N), &beta, dC,
                          int(N)));
    CUDA_OK(cudaMemcpy(c_nat.data(), dC, elems * sizeof(double),
                       cudaMemcpyDeviceToHost));

    CUBLAS_OK(cublasDgemm(h_emu, CUBLAS_OP_N, CUBLAS_OP_N, int(N), int(N),
                          int(N), &alpha, dA, int(N), dB, int(N), &beta, dC,
                          int(N)));
    CUDA_OK(cudaMemcpy(c_emu.data(), dC, elems * sizeof(double),
                       cudaMemcpyDeviceToHost));

    M1Plan plan_v0{M1Variant::V0, 16, {128, 128, 64, 3, 0}, 0, 0};
    if (dgemm_m1(nullptr, plan_v0, N, N, N, dA, N, dB, N, dC, N, nullptr, &ws) !=
        0)
      exit(8);
    CUDA_OK(cudaMemcpy(c_v0.data(), dC, elems * sizeof(double),
                       cudaMemcpyDeviceToHost));

    uint64_t max_ulp_nat = 0, max_ulp_emu = 0, max_ulp_v0 = 0;
    double max_enorm_nat = 0, max_enorm_emu = 0, max_enorm_v0 = 0;
    for (int s = 0; s < 256; ++s) {
      int64_t i = (s * 37) % N;
      int64_t j = (s * 71) % N;
      long double truth = 0.0L, ab = 0.0L;
      for (int64_t h = 0; h < N; ++h) {
        long double a = hA[i + h * N];
        long double b = hB[h + j * N];
        truth += a * b;
        ab += std::fabsl(a * b);
      }
      double ref = double(truth);
      size_t idx = size_t(i + j * N);
      max_ulp_nat = std::max(max_ulp_nat, ulp_dist(c_nat[idx], ref));
      max_ulp_emu = std::max(max_ulp_emu, ulp_dist(c_emu[idx], ref));
      max_ulp_v0 = std::max(max_ulp_v0, ulp_dist(c_v0[idx], ref));
      if (ab > 0.0L) {
        max_enorm_nat = std::max(max_enorm_nat,
                                 double(std::fabsl(c_nat[idx] - truth) / ab));
        max_enorm_emu = std::max(max_enorm_emu,
                                 double(std::fabsl(c_emu[idx] - truth) / ab));
        max_enorm_v0 = std::max(max_enorm_v0,
                                double(std::fabsl(c_v0[idx] - truth) / ab));
      }
    }
    printf("ACCURACY N=1024 %-7s | Native: max_ulp=%3llu e_norm=%.2e | cuBLAS-Emu: max_ulp=%3llu e_norm=%.2e | V0(s=16): max_ulp=%3llu e_norm=%.2e\n",
           dists[d], (unsigned long long)max_ulp_nat, max_enorm_nat,
           (unsigned long long)max_ulp_emu, max_enorm_emu,
           (unsigned long long)max_ulp_v0, max_enorm_v0);
  }
  printf("\n");
  CUDA_OK(cudaFree(dA));
  CUDA_OK(cudaFree(dB));
  CUDA_OK(cudaFree(dC));
}

int main() {
  cublasHandle_t h_nat, h_emu;
  CUBLAS_OK(cublasCreate(&h_nat));
  CUBLAS_OK(cublasSetMathMode(h_nat, CUBLAS_DEFAULT_MATH));
  CUBLAS_OK(cublasCreate(&h_emu));
  CUBLAS_OK(cublasSetMathMode(h_emu, CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH));
  CUBLAS_OK(cublasSetEmulationStrategy(h_emu, CUBLAS_EMULATION_STRATEGY_EAGER));

  M1Workspace ws;
  accuracy_check(h_nat, h_emu, ws);

  const char *bench_dists[] = {"uniform", "phi=4"};
  for (int bd = 0; bd < 2; ++bd) {
    printf("=== BENCHMARK DISTRIBUTION: %s ===\n", bench_dists[bd]);
    for (int64_t N : {2048LL, 4096LL, 8192LL}) {
      size_t elems = size_t(N) * size_t(N);
      std::vector<double> hA(elems), hB(elems);
      std::mt19937_64 rng(181 + bd * 100);
      std::uniform_real_distribution<double> u(-1.0, 1.0);
      std::normal_distribution<double> nd(0.0, 1.0);
      for (size_t i = 0; i < elems; ++i) {
        if (bd == 0) {
          hA[i] = u(rng);
          hB[i] = u(rng);
        } else {
          hA[i] = (u(rng) * 0.5) * std::exp(4.0 * nd(rng));
          hB[i] = (u(rng) * 0.5) * std::exp(4.0 * nd(rng));
        }
      }
      double *dA = nullptr, *dB = nullptr, *dC = nullptr;
      CUDA_OK(cudaMalloc(&dA, elems * sizeof(double)));
      CUDA_OK(cudaMalloc(&dB, elems * sizeof(double)));
      CUDA_OK(cudaMalloc(&dC, elems * sizeof(double)));
      CUDA_OK(cudaMemcpy(dA, hA.data(), elems * sizeof(double),
                         cudaMemcpyHostToDevice));
      CUDA_OK(cudaMemcpy(dB, hB.data(), elems * sizeof(double),
                         cudaMemcpyHostToDevice));

      double alpha = 1.0, beta = 0.0;
      int reps = (N >= 8192) ? 6 : 10;

      double nat_tf = median_tflops(N, reps, [&]() {
        CUBLAS_OK(cublasDgemm(h_nat, CUBLAS_OP_N, CUBLAS_OP_N, int(N), int(N),
                              int(N), &alpha, dA, int(N), dB, int(N), &beta, dC,
                              int(N)));
      });

      double emu_tf = median_tflops(N, reps, [&]() {
        CUBLAS_OK(cublasDgemm(h_emu, CUBLAS_OP_N, CUBLAS_OP_N, int(N), int(N),
                              int(N), &alpha, dA, int(N), dB, int(N), &beta, dC,
                              int(N)));
      });

      M1Plan plan_v0{M1Variant::V0, 16, {128, 128, 64, 3, 0}, 0, 0};
      M1Diag d0{};
      for (int w = 0; w < 2; ++w)
        if (dgemm_m1(nullptr, plan_v0, N, N, N, dA, N, dB, N, dC, N, nullptr,
                     &ws) != 0)
          exit(4);
      std::vector<double> tf_v0;
      for (int r = 0; r < reps; ++r) {
        if (dgemm_m1(nullptr, plan_v0, N, N, N, dA, N, dB, N, dC, N, &d0, &ws) !=
            0)
          exit(5);
        tf_v0.push_back(2.0 * double(N) * double(N) * double(N) /
                        (double(d0.total_ms) * 1e9));
      }
      std::sort(tf_v0.begin(), tf_v0.end());
      double v0_tf = 0.5 * (tf_v0[reps / 2 - 1] + tf_v0[reps / 2]);

      M1Plan plan_v1{M1Variant::V1, 16, {64, 32, 64, 3, 0}, 0, 0};
      M1Diag d1{};
      for (int w = 0; w < 2; ++w)
        if (dgemm_m1(nullptr, plan_v1, N, N, N, dA, N, dB, N, dC, N, nullptr,
                     &ws) != 0)
          exit(6);
      std::vector<double> tf_v1;
      for (int r = 0; r < reps; ++r) {
        if (dgemm_m1(nullptr, plan_v1, N, N, N, dA, N, dB, N, dC, N, &d1, &ws) !=
            0)
          exit(7);
        tf_v1.push_back(2.0 * double(N) * double(N) * double(N) /
                        (double(d1.total_ms) * 1e9));
      }
      std::sort(tf_v1.begin(), tf_v1.end());
      double v1_tf = 0.5 * (tf_v1[reps / 2 - 1] + tf_v1[reps / 2]);

      printf("%-7s N=%5lld | Native: %5.2f | cuBLAS-Emu: %6.2f | V0-TN(s=16): %6.2f (%.1fx Nat, %+.1f%% Emu) [scan=%.2f enc=%.2f gemm=%.2f crt=%.2f tot=%.2f ms] | V1-Fused: %5.2f\n",
             bench_dists[bd], (long long)N, nat_tf, emu_tf, v0_tf, v0_tf / nat_tf,
             100.0 * (v0_tf / emu_tf - 1.0), d0.scan_ms, d0.encode_ms,
             d0.modgemm_ms, d0.crt_pack_ms, d0.total_ms, v1_tf);
      fflush(stdout);

      CUDA_OK(cudaFree(dA));
      CUDA_OK(cudaFree(dB));
      CUDA_OK(cudaFree(dC));
    }
    printf("\n");
  }
  CUBLAS_OK(cublasDestroy(h_nat));
  CUBLAS_OK(cublasDestroy(h_emu));
  return 0;
}
