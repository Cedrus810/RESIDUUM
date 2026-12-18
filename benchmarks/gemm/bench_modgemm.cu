#include "kernels/sm120/int8_gemm/modgemm.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <cutlass/gemm/device/gemm.h>
#include <cutlass/gemm/device/gemm_batched.h>
#include <random>
#include <vector>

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

// CUTLASS v4.9.0 INT8 TensorOp m16n8k32 baseline (RowMajor A, ColumnMajor B,
// ColumnMajor C, int32 accum — native TN layout for maximum CUTLASS INT8 speed).
using CutlassInt8Gemm = cutlass::gemm::device::Gemm<
    int8_t, cutlass::layout::RowMajor,
    int8_t, cutlass::layout::ColumnMajor,
    int32_t, cutlass::layout::ColumnMajor,
    int32_t,
    cutlass::arch::OpClassTensorOp,
    cutlass::arch::Sm80,
    cutlass::gemm::GemmShape<128, 128, 64>,
    cutlass::gemm::GemmShape<64, 64, 64>,
    cutlass::gemm::GemmShape<16, 8, 32>,
    cutlass::epilogue::thread::LinearCombination<int32_t, 4, int32_t, int32_t>,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,
    3>;

using CutlassInt8GemmBatched = cutlass::gemm::device::GemmBatched<
    int8_t, cutlass::layout::RowMajor,
    int8_t, cutlass::layout::ColumnMajor,
    int32_t, cutlass::layout::ColumnMajor,
    int32_t,
    cutlass::arch::OpClassTensorOp,
    cutlass::arch::Sm80,
    cutlass::gemm::GemmShape<128, 128, 64>,
    cutlass::gemm::GemmShape<64, 64, 64>,
    cutlass::gemm::GemmShape<16, 8, 32>,
    cutlass::epilogue::thread::LinearCombination<int32_t, 4, int32_t, int32_t>,
    cutlass::gemm::threadblock::GemmBatchedIdentityThreadblockSwizzle,
    3>;

template <typename Fn>
static double bench(const char *label, int64_t N, int batch, Fn &&fn) {
  cudaEvent_t start, stop;
  CUDA_OK(cudaEventCreate(&start));
  CUDA_OK(cudaEventCreate(&stop));
  for (int w = 0; w < 5; ++w)
    fn();
  CUDA_OK(cudaDeviceSynchronize());

  std::vector<double> tops;
  constexpr int reps = 20;
  for (int r = 0; r < reps; ++r) {
    CUDA_OK(cudaEventRecord(start));
    fn();
    CUDA_OK(cudaEventRecord(stop));
    CUDA_OK(cudaEventSynchronize(stop));
    float ms = 0;
    CUDA_OK(cudaEventElapsedTime(&ms, start, stop));
    double ops = double(batch) * 2.0 * double(N) * double(N) * double(N);
    tops.push_back(ops / (double(ms) * 1e9));
  }
  std::sort(tops.begin(), tops.end());
  double med = 0.5 * (tops[reps / 2 - 1] + tops[reps / 2]);
  double p10 = tops[reps / 10];
  double p90 = tops[reps - 1 - reps / 10];
  printf("%-26s N=%5lld  batch=%2d  median=%7.2f TOPS  p10=%7.2f  p90=%7.2f\n",
         label, (long long)N, batch, med, p10, p90);
  fflush(stdout);
  CUDA_OK(cudaEventDestroy(start));
  CUDA_OK(cudaEventDestroy(stop));
  return med;
}

static void verify_vs_cutlass(int64_t N, int batch, const uint32_t *h_mod,
                              const int32_t *dC, const uint8_t *dR) {
  size_t mat = size_t(N) * size_t(N);
  std::vector<int32_t> hC(mat);
  std::vector<uint8_t> hR(mat);
  for (int b : {0, batch - 1}) {
    CUDA_OK(cudaMemcpy(hC.data(), dC + size_t(b) * mat, mat * sizeof(int32_t),
                       cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(hR.data(), dR + size_t(b) * mat, mat,
                       cudaMemcpyDeviceToHost));
    uint32_t p = h_mod[b];
    for (int s = 0; s < 64; ++s) {
      size_t idx = (size_t(s) * 9973 + size_t(b) * 131) % mat;
      int64_t r = int64_t(hC[idx]) % int64_t(p);
      if (r < 0)
        r += int64_t(p);
      if (hR[idx] != uint8_t(r)) {
        fprintf(stderr,
                "BENCH VERIFY FAIL N=%lld batch=%d idx=%zu p=%u got=%u want=%lld (int32=%d)\n",
                (long long)N, b, idx, p, unsigned(hR[idx]), (long long)r, hC[idx]);
        exit(9);
      }
    }
  }
}

int main() {
  const ModGemmConfig cfg_tn{128, 128, 64, 3, 133120};
  constexpr int kBatch = 16;
  const uint32_t h_mod[kBatch] = {255, 253, 251, 247, 241, 239, 233, 229,
                                  227, 223, 211, 199, 197, 193, 191, 181};
  int h_chunks[kBatch];
  for (int b = 0; b < kBatch; ++b)
    h_chunks[b] = 133120;

  for (int64_t N : {2048LL, 4096LL, 8192LL}) {
    size_t elems = size_t(N) * size_t(N);
    std::vector<int8_t> hA(elems), hB(elems);
    std::mt19937 rng(181);
    std::uniform_int_distribution<int> dist(-90, 90);
    for (size_t i = 0; i < elems; ++i) {
      hA[i] = int8_t(dist(rng));
      hB[i] = int8_t(dist(rng));
    }
    int8_t *dA = nullptr, *dB = nullptr;
    uint8_t *dR = nullptr;
    int32_t *dC = nullptr;
    CUDA_OK(cudaMalloc(&dA, size_t(kBatch) * elems));
    CUDA_OK(cudaMalloc(&dB, size_t(kBatch) * elems));
    CUDA_OK(cudaMalloc(&dR, size_t(kBatch) * elems));
    CUDA_OK(cudaMalloc(&dC, size_t(kBatch) * elems * sizeof(int32_t)));
    for (int b = 0; b < kBatch; ++b) {
      CUDA_OK(cudaMemcpy(dA + size_t(b) * elems, hA.data(), elems,
                         cudaMemcpyHostToDevice));
      CUDA_OK(cudaMemcpy(dB + size_t(b) * elems, hB.data(), elems,
                         cudaMemcpyHostToDevice));
    }

    // 1. Fair 1:1 Single-GEMM comparison
    CutlassInt8Gemm gemm_op;
    CutlassInt8Gemm::Arguments args(
        {int(N), int(N), int(N)},
        {dA, int(N)}, {dB, int(N)}, {dC, int(N)}, {dC, int(N)},
        {1, 0});
    size_t ws_size = CutlassInt8Gemm::get_workspace_size(args);
    void *ws = nullptr;
    if (ws_size)
      CUDA_OK(cudaMalloc(&ws, ws_size));
    if (gemm_op.can_implement(args) != cutlass::Status::kSuccess ||
        gemm_op.initialize(args, ws) != cutlass::Status::kSuccess) {
      fprintf(stderr, "CUTLASS single failed N=%lld\n", (long long)N);
      exit(3);
    }
    double cutlass_single = bench("cutlass_int8_single", N, 1, [&]() {
      if (gemm_op() != cutlass::Status::kSuccess)
        exit(4);
    });
    if (ws)
      CUDA_OK(cudaFree(ws));

    double mod_single = bench("modgemm_tn_single", N, 1, [&]() {
      if (modgemm_tn(nullptr, cfg_tn, h_mod[0], N, N, N, dA, dB, dR, N) != 0)
        exit(7);
    });
    verify_vs_cutlass(N, 1, h_mod, dC, dR);

    // 2. Fair 16:16 Batched-GEMM comparison
    CutlassInt8GemmBatched bgemm_op;
    CutlassInt8GemmBatched::Arguments bargs(
        {int(N), int(N), int(N)},
        {dA, int(N)}, int64_t(elems),
        {dB, int(N)}, int64_t(elems),
        {dC, int(N)}, int64_t(elems),
        {dC, int(N)}, int64_t(elems),
        {1, 0},
        kBatch);
    if (bgemm_op.can_implement(bargs) != cutlass::Status::kSuccess ||
        bgemm_op.initialize(bargs) != cutlass::Status::kSuccess) {
      fprintf(stderr, "CUTLASS batched failed N=%lld\n", (long long)N);
      exit(5);
    }
    double cutlass_batched = bench("cutlass_int8_batched16", N, kBatch, [&]() {
      if (bgemm_op() != cutlass::Status::kSuccess)
        exit(6);
    });

    double mod_batched = bench("modgemm_tn_batched16", N, kBatch, [&]() {
      if (modgemm_tn_batched(nullptr, kBatch, h_mod, h_chunks, N, N, N, dA, dB,
                             dR, N) != 0)
        exit(8);
    });
    verify_vs_cutlass(N, kBatch, h_mod, dC, dR);

    printf("  G1 FAIR RATIO N=%5lld | 1:1 single = %5.1f%% (%.2f / %.2f) | 16:16 batched = %5.1f%% (%.2f / %.2f) | output_verify=PASS\n\n",
           (long long)N,
           100.0 * mod_single / cutlass_single, mod_single, cutlass_single,
           100.0 * mod_batched / cutlass_batched, mod_batched, cutlass_batched);
    fflush(stdout);

    CUDA_OK(cudaFree(dA));
    CUDA_OK(cudaFree(dB));
    CUDA_OK(cudaFree(dR));
    CUDA_OK(cudaFree(dC));
  }
  return 0;
}
