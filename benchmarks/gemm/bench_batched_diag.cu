// Diagnostic: why does modgemm_tn_batched measure 526 TOPS in bench_modgemm but
// 611 TOPS inside the V0 pipeline at N=4096, and is a per-modulus launch loop
// faster than the 3D-grid batched launch at N=8192?
//
// Same kernel, same shapes; varies (a) input planes: real encoded residues of
// uniform [-1,1) vs random int8 [-90,90] copied to every plane (bench_modgemm),
// (b) timing: back-to-back reps vs a 20 ms host idle before each rep,
// (c) launch: one 3D-grid batched launch vs 16 modgemm_tn launches,
// plus (d) the full dgemm_m1 V0 pipeline's modgemm_ms for both launch modes.
// Every rep also samples SM clock and power via NVML right after it finishes.
#include "arithmetic/bounds/certify.h"
#include "arithmetic/bounds/plan_bits.h"
#include "blas/gemm/dgemm_m1.h"
#include "kernels/sm120/encode/encode.h"
#include "kernels/sm120/int8_gemm/modgemm.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <nvml.h>
#include <random>
#include <thread>
#include <vector>

using namespace residuum;
using namespace residuum::arith;
using namespace residuum::sm120;

#define CUDA_OK(x)                                                             \
  do {                                                                         \
    cudaError_t e_ = (x);                                                      \
    if (e_ != cudaSuccess) {                                                   \
      fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__,  \
              __LINE__);                                                       \
      exit(2);                                                                 \
    }                                                                          \
  } while (0)

static nvmlDevice_t g_dev;

struct Stats {
  double med, p10, p90, mhz, watt;
};

static double pick(std::vector<double> v, double f) {
  std::sort(v.begin(), v.end());
  return v[size_t(f * double(v.size() - 1) + 0.5)];
}

// fn() enqueues the work; returns TOPS stats over reps, with NVML samples.
template <typename Fn>
static Stats run(double ops, int reps, int idle_ms, Fn &&fn) {
  cudaEvent_t a, b;
  CUDA_OK(cudaEventCreate(&a));
  CUDA_OK(cudaEventCreate(&b));
  for (int w = 0; w < 5; ++w)
    fn();
  CUDA_OK(cudaDeviceSynchronize());
  std::vector<double> tops, mhz, watt;
  for (int r = 0; r < reps; ++r) {
    if (idle_ms > 0)
      std::this_thread::sleep_for(std::chrono::milliseconds(idle_ms));
    CUDA_OK(cudaEventRecord(a));
    fn();
    CUDA_OK(cudaEventRecord(b));
    CUDA_OK(cudaEventSynchronize(b));
    float ms = 0;
    CUDA_OK(cudaEventElapsedTime(&ms, a, b));
    tops.push_back(ops / (double(ms) * 1e9));
    unsigned clk = 0, mw = 0;
    nvmlDeviceGetClockInfo(g_dev, NVML_CLOCK_SM, &clk);
    nvmlDeviceGetPowerUsage(g_dev, &mw);
    mhz.push_back(clk);
    watt.push_back(mw / 1000.0);
  }
  CUDA_OK(cudaEventDestroy(a));
  CUDA_OK(cudaEventDestroy(b));
  return {pick(tops, 0.5), pick(tops, 0.1), pick(tops, 0.9), pick(mhz, 0.5),
          pick(watt, 0.5)};
}

static void print(const char *label, int64_t N, const Stats &s) {
  printf("N=%5lld %-34s median=%7.2f TOPS  p10=%7.2f  p90=%7.2f  sm_clk=%4.0f MHz  power=%5.1f W\n",
         (long long)N, label, s.med, s.p10, s.p90, s.mhz, s.watt);
  fflush(stdout);
}

int main() {
  if (nvmlInit_v2() != NVML_SUCCESS ||
      nvmlDeviceGetHandleByIndex_v2(0, &g_dev) != NVML_SUCCESS) {
    fprintf(stderr, "NVML init failed\n");
    return 3;
  }
  const basis::Table *t = find_basis(16);
  const ModGemmConfig cfg{128, 128, 64, 3, 0};

  for (int64_t N : {2048LL, 4096LL, 8192LL}) {
    const int64_t m = N, n = N, k = N;
    const size_t elems = size_t(N) * size_t(N);
    const int S = t->s;
    const double ops16 = 2.0 * double(S) * double(N) * double(N) * double(N);
    const int reps = N >= 8192 ? 10 : 20;

    // Inputs: uniform [-1,1), same generator and seed as bench_v0.
    std::vector<double> hA(elems), hB(elems);
    std::mt19937_64 rng(181);
    std::uniform_real_distribution<double> u(-1.0, 1.0);
    for (size_t i = 0; i < elems; ++i) {
      hA[i] = u(rng);
      hB[i] = u(rng);
    }
    double *dA, *dB, *dC;
    CUDA_OK(cudaMalloc(&dA, elems * sizeof(double)));
    CUDA_OK(cudaMalloc(&dB, elems * sizeof(double)));
    CUDA_OK(cudaMalloc(&dC, elems * sizeof(double)));
    CUDA_OK(cudaMemcpy(dA, hA.data(), elems * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(dB, hB.data(), elems * sizeof(double), cudaMemcpyHostToDevice));

    // Encoded planes exactly as dgemm_m1 builds them for the TN path.
    BitBudget q = plan_bits(*t, k);
    int32_t *d_a, *d_b;
    uint8_t *d_exa, *d_exb;
    uint32_t *d_u, *d_v, *d_fa, *d_fb;
    int8_t *xr, *yr, *xr_rand, *yr_rand;
    uint8_t *R0, *R1;
    CUDA_OK(cudaMalloc(&d_a, m * sizeof(int32_t)));
    CUDA_OK(cudaMalloc(&d_b, n * sizeof(int32_t)));
    CUDA_OK(cudaMalloc(&d_exa, m));
    CUDA_OK(cudaMalloc(&d_exb, n));
    CUDA_OK(cudaMalloc(&d_u, 4 * sizeof(uint32_t)));
    CUDA_OK(cudaMalloc(&d_v, 4 * sizeof(uint32_t)));
    CUDA_OK(cudaMalloc(&d_fa, sizeof(uint32_t)));
    CUDA_OK(cudaMalloc(&d_fb, sizeof(uint32_t)));
    CUDA_OK(cudaMalloc(&xr, size_t(S) * elems));
    CUDA_OK(cudaMalloc(&yr, size_t(S) * elems));
    CUDA_OK(cudaMalloc(&xr_rand, size_t(S) * elems));
    CUDA_OK(cudaMalloc(&yr_rand, size_t(S) * elems));
    CUDA_OK(cudaMalloc(&R0, size_t(S) * elems));
    CUDA_OK(cudaMalloc(&R1, size_t(S) * elems));
    if (scan_matrix(nullptr, 0, m, k, dA, m, q.qa, {d_a, d_exa, d_u, d_fa}) ||
        scan_matrix(nullptr, 1, k, n, dB, k, q.qb, {d_b, d_exb, d_v, d_fb}))
      return 4;
    uint32_t hu[4]{}, hv[4]{};
    CUDA_OK(cudaMemcpy(hu, d_u, sizeof(hu), cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(hv, d_v, sizeof(hv), cudaMemcpyDeviceToHost));
    Certificate cert = certify(*t, k, hu, hv, 4, 64);
    if (!cert.unique_crt)
      return 5;
    if (encode_matrix_a_rowmajor(nullptr, *t, m, k, dA, m, d_a, xr) ||
        encode_matrix(nullptr, 1, *t, k, n, dB, k, d_b, yr))
      return 6;
    {
      std::vector<int8_t> hr(elems);
      std::mt19937 r8(181);
      std::uniform_int_distribution<int> dist(-90, 90);
      for (auto &v : hr) v = int8_t(dist(r8));
      for (int l = 0; l < S; ++l)
        CUDA_OK(cudaMemcpy(xr_rand + size_t(l) * elems, hr.data(), elems, cudaMemcpyHostToDevice));
      for (auto &v : hr) v = int8_t(dist(r8));
      for (int l = 0; l < S; ++l)
        CUDA_OK(cudaMemcpy(yr_rand + size_t(l) * elems, hr.data(), elems, cudaMemcpyHostToDevice));
    }
    CUDA_OK(cudaDeviceSynchronize());

    auto batched = [&](const int8_t *X, const int8_t *Y, uint8_t *R) {
      if (modgemm_tn_batched(nullptr, S, t->moduli, cert.chunk, m, n, k, X, Y, R, m))
        exit(7);
    };
    auto per_mod = [&](const int8_t *X, const int8_t *Y, uint8_t *R) {
      for (int l = 0; l < S; ++l) {
        ModGemmConfig c = cfg;
        c.chunk = cert.chunk[l];
        if (modgemm_tn(nullptr, c, t->moduli[l], m, n, k, X + size_t(l) * elems,
                       Y + size_t(l) * elems, R + size_t(l) * elems, m))
          exit(8);
      }
    };

    // Same results from both launch modes on the encoded planes.
    batched(xr, yr, R0);
    per_mod(xr, yr, R1);
    CUDA_OK(cudaDeviceSynchronize());
    {
      std::vector<uint8_t> h0(size_t(S) * elems), h1(size_t(S) * elems);
      CUDA_OK(cudaMemcpy(h0.data(), R0, h0.size(), cudaMemcpyDeviceToHost));
      CUDA_OK(cudaMemcpy(h1.data(), R1, h1.size(), cudaMemcpyDeviceToHost));
      printf("N=%5lld batched vs per-modulus R planes: %s\n", (long long)N,
             std::memcmp(h0.data(), h1.data(), h0.size()) == 0 ? "IDENTICAL" : "DIFFERENT");
      if (std::memcmp(h0.data(), h1.data(), h0.size()) != 0)
        return 9;
    }

    print("batched  encoded  back-to-back", N, run(ops16, reps, 0, [&] { batched(xr, yr, R0); }));
    print("batched  random   back-to-back", N, run(ops16, reps, 0, [&] { batched(xr_rand, yr_rand, R0); }));
    print("batched  encoded  idle20ms", N, run(ops16, reps, 20, [&] { batched(xr, yr, R0); }));
    print("per-mod  encoded  back-to-back", N, run(ops16, reps, 0, [&] { per_mod(xr, yr, R1); }));
    print("per-mod  random   back-to-back", N, run(ops16, reps, 0, [&] { per_mod(xr_rand, yr_rand, R1); }));
    print("per-mod  encoded  idle20ms", N, run(ops16, reps, 20, [&] { per_mod(xr, yr, R1); }));

    // Full V0 pipeline, both launch modes: modgemm stage and end-to-end.
    blas::M1Workspace ws;
    for (int launch : {0, 1}) {
      blas::M1Plan plan{blas::M1Variant::V0, 16, {128, 128, 64, 3, 0}, 0, 0, launch};
      std::vector<double> g, tot;
      blas::M1Diag d{};
      for (int w = 0; w < 2; ++w)
        if (blas::dgemm_m1(nullptr, plan, m, n, k, dA, m, dB, k, dC, m, nullptr, &ws))
          return 10;
      for (int r = 0; r < reps; ++r) {
        if (blas::dgemm_m1(nullptr, plan, m, n, k, dA, m, dB, k, dC, m, &d, &ws))
          return 11;
        g.push_back(ops16 / (double(d.modgemm_ms) * 1e9));
        tot.push_back(2.0 * double(N) * double(N) * double(N) / (double(d.total_ms) * 1e9));
      }
      printf("N=%5lld V0 pipeline launch=%-12s modgemm median=%7.2f TOPS (p10=%7.2f p90=%7.2f) | end-to-end median=%6.2f FP64 TFLOP/s (p10=%6.2f p90=%6.2f)\n",
             (long long)N, launch ? "per-modulus" : "batched", pick(g, 0.5), pick(g, 0.1),
             pick(g, 0.9), pick(tot, 0.5), pick(tot, 0.1), pick(tot, 0.9));
      fflush(stdout);
    }
    printf("\n");

    for (void *p : {(void *)dA, (void *)dB, (void *)dC, (void *)d_a, (void *)d_b,
                    (void *)d_exa, (void *)d_exb, (void *)d_u, (void *)d_v,
                    (void *)d_fa, (void *)d_fb, (void *)xr, (void *)yr,
                    (void *)xr_rand, (void *)yr_rand, (void *)R0, (void *)R1})
      CUDA_OK(cudaFree(p));
  }
  nvmlShutdown();
  return 0;
}
