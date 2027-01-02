// P1 GPU experiment: Fixed 15-moduli end-to-end + stage breakdown & 2D CTA scheduling sweep.
// Usage: bench_p1 OUT.csv STAGE.csv N PROCESS
// Measures normal (dist=1), NN, alpha=1, beta=0.
// End-to-end timing (20 reps, 2 warmups) is kept strictly separate from stage breakdown (5 reps).
// Verifies bit-for-bit equality (memcmp) of every CTA swizzle variant against baseline 4x0.
#include "../../benchmarks/common/matrices.h"
#include "../../benchmarks/common/protocol.h"
#include "kernels/sm120/int8_gemm/modgemm_tma.cuh"
#include "runtime/runtime.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cublas_v2.h>
#include <functional>
#include <gemmul8.hpp>
#include <memory>
#include <string>
#include <vector>

using namespace residuum;
using runtime::Stage;

#define OK(x)                                                                  \
  do {                                                                         \
    if (int rc_ = int(x)) {                                                    \
      fprintf(stderr, "%s:%d rc=%d: %s\n", __FILE__, __LINE__, rc_, #x);       \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)

static double quantile_ms(std::vector<float> v, double p) {
  std::sort(v.begin(), v.end());
  if (p == 0.5 && (v.size() % 2 == 0))
    return 0.5 * (v[v.size() / 2 - 1] + v[v.size() / 2]);
  return v[size_t(p * (v.size() - 1) + 0.5)];
}

struct Case {
  std::string name;
  int group = 0, group_n = 0;
  bool nostrassen = false;
  enum Kind { Fixed15, NativeLevel, Gemmul8_15, CublasNative } kind;
  int reps = 20;
};

int main(int argc, char **argv) {
  if (argc < 5) {
    fprintf(stderr, "Usage: bench_p1 E2E.csv STAGE.csv N PROCESS\n");
    return 2;
  }
  const std::string e2e_path = argv[1];
  const std::string stage_path = argv[2];
  const int64_t n = atoll(argv[3]);
  const int proc = atoi(argv[4]);
  const size_t numbers = size_t(n) * size_t(n), bytes = numbers * sizeof(double);

  std::vector<double> hA(numbers), hB(numbers), hC(numbers), hRef;
  fill(hA, n, 1, 3); // dist=1 (normal), seed = 2*1+1 = 3
  fill(hB, n, 1, 4); // dist=1 (normal), seed = 2*1+2 = 4

  double *dA, *dB, *dC;
  OK(cudaMalloc(&dA, bytes));
  OK(cudaMalloc(&dB, bytes));
  OK(cudaMalloc(&dC, bytes));
  OK(cudaMemcpy(dA, hA.data(), bytes, cudaMemcpyHostToDevice));
  OK(cudaMemcpy(dB, hB.data(), bytes, cudaMemcpyHostToDevice));

  std::vector<Case> cases = {
      {"fixed15_g4x0", 4, 0, false, Case::Fixed15, 20},
      {"fixed15_g8x0", 8, 0, false, Case::Fixed15, 20},
      {"fixed15_g4x4", 4, 4, false, Case::Fixed15, 20},
      {"fixed15_g8x4", 8, 4, false, Case::Fixed15, 20},
      {"fixed15_g4x8", 4, 8, false, Case::Fixed15, 20},
      {"nativelevel", 4, 0, false, Case::NativeLevel, 20},
      {"gemmul8_15_fast", 0, 0, false, Case::Gemmul8_15, 20},
      {"cublas_native", 0, 0, false, Case::CublasNative, n >= 8192 ? 3 : 10},
  };
  if (n >= 8192)
    cases.push_back({"fixed15_nostrassen", 4, 0, true, Case::Fixed15, 20});

  FILE *fe = fopen(e2e_path.c_str(), "a");
  FILE *fs = fopen(stage_path.c_str(), "a");
  if (!fe || !fs) return 1;
  if (ftell(fe) == 0)
    fprintf(fe, "process,n,name,s,strassen,group,group_n,bit_exact,workspace_bytes,median_ms,p10_ms,p90_ms,all_ms\n");
  if (ftell(fs) == 0)
    fprintf(fs, "process,n,name,s,strassen,scan_ms,sync_ms,bound_ms,encode_ms,modgemm_ms,crt_ms,total_diag_ms\n");

  cudaEvent_t e0, e1;
  OK(cudaEventCreate(&e0));
  OK(cudaEventCreate(&e1));

  // First compute reference bits on proc 0 from baseline fixed15_g4x0
  if (proc == 0) {
    sm120::tma::forced_group = 4;
    sm120::tma::forced_group_n = 0;
    runtime::Handle *h;
    OK(runtime::create(&h));
    Contract c{Accuracy::FixedModuli};
    c.moduli = 15;
    OK(runtime::dgemm(h, nullptr, c, 'N', 'N', n, n, n, 1.0, dA, n, dB, n, 0.0, dC, n));
    OK(cudaDeviceSynchronize());
    hRef.resize(numbers);
    OK(cudaMemcpy(hRef.data(), dC, bytes, cudaMemcpyDeviceToHost));
    OK(runtime::destroy(h));
  }

  for (size_t idx = 0; idx < cases.size(); ++idx) {
    const Case &cs = cases[(idx + size_t(proc) * cases.size() / 3) % cases.size()];
    sm120::tma::forced_group = cs.group;
    sm120::tma::forced_group_n = cs.group_n;

    OK(cudaMemset(dC, 0xff, bytes));
    std::vector<float> times;
    int actual_s = 0, actual_strassen = 0;
    size_t ws_bytes = 0;
    std::string bit_exact = "-";

    if (cs.kind == Case::Fixed15 || cs.kind == Case::NativeLevel) {
      runtime::Handle *h;
      OK(runtime::create(&h));
      if (cs.nostrassen)
        OK(runtime::set_budget(h, runtime::Budget::Balanced));
      Contract c{cs.kind == Case::Fixed15 ? Accuracy::FixedModuli : Accuracy::NativeLevel};
      if (cs.kind == Case::Fixed15) c.moduli = 15;
      auto run_once = [&]() {
        OK(runtime::dgemm(h, nullptr, c, 'N', 'N', n, n, n, 1.0, dA, n, dB, n, 0.0, dC, n));
      };
      // E2E timing (no diagnostics sync during timing)
      for (int r = -2; r < cs.reps; ++r) {
        float t = 0;
        OK(cudaEventRecord(e0));
        run_once();
        OK(cudaEventRecord(e1));
        OK(cudaEventSynchronize(e1));
        OK(cudaEventElapsedTime(&t, e0, e1));
        if (r >= 0) times.push_back(t);
      }
      dispatch::KernelPlan kp{};
      runtime::plan_info(h, &kp);
      actual_s = kp.basis_s;
      actual_strassen = kp.strassen;
      ws_bytes = size_t(kp.workspace_bytes);

      if (proc == 0 && cs.kind == Case::Fixed15) {
        OK(cudaMemcpy(hC.data(), dC, bytes, cudaMemcpyDeviceToHost));
        bit_exact = (memcmp(hC.data(), hRef.data(), bytes) == 0) ? "PASS" : "FAIL";
      }

      // Separate stage breakdown (5 reps)
      std::vector<float> st[int(Stage::Count)];
      for (int r = 0; r < 5; ++r) {
        run_once();
        runtime::Diagnostics g{};
        OK(runtime::diagnostics(h, &g));
        for (int s = 0; s < int(Stage::Count); ++s)
          st[s].push_back(g.ms[s]);
      }
      auto med = [&](Stage s) { return quantile_ms(st[int(s)], 0.5); };
      fprintf(fs, "%d,%lld,%s,%d,%d,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f\n",
              proc, (long long)n, cs.name.c_str(), actual_s, actual_strassen,
              med(Stage::Scan), med(Stage::Sync), med(Stage::Product),
              med(Stage::Encode), med(Stage::Modgemm), med(Stage::Crt), med(Stage::Total));
      fflush(fs);
      OK(runtime::destroy(h));
    } else if (cs.kind == Case::Gemmul8_15) {
      cublasHandle_t h;
      OK(cublasCreate(&h));
      void *blas_ws = nullptr, *work = nullptr;
      const size_t kBlasWork = size_t(32) << 20;
      OK(cudaMalloc(&blas_ws, kBlasWork));
      OK(cublasSetWorkspace(h, blas_ws, kBlasWork));
      const double one = 1.0, zero = 0.0;
      size_t need = size_t(gemmul8::gemm<gemmul8::Backend::INT8>(
          h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one, dA, n, dB, n, &zero, dC, n, 15, true, nullptr)[0]);
      OK(cudaMalloc(&work, need));
      ws_bytes = need + kBlasWork;
      actual_s = 15;
      for (int r = -2; r < cs.reps; ++r) {
        float t = 0;
        OK(cudaEventRecord(e0));
        gemmul8::gemm<gemmul8::Backend::INT8>(
            h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one, dA, n, dB, n, &zero, dC, n, 15, true, work);
        OK(cudaEventRecord(e1));
        OK(cudaEventSynchronize(e1));
        OK(cudaEventElapsedTime(&t, e0, e1));
        if (r >= 0) times.push_back(t);
      }
      cudaFree(work);
      cudaFree(blas_ws);
      cublasDestroy(h);
    } else {
      cublasHandle_t h;
      OK(cublasCreate(&h));
      OK(cublasSetMathMode(h, CUBLAS_DEFAULT_MATH));
      const double one = 1.0, zero = 0.0;
      for (int r = -2; r < cs.reps; ++r) {
        float t = 0;
        OK(cudaEventRecord(e0));
        OK(cublasDgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, int(n), int(n), int(n), &one, dA, int(n), dB, int(n), &zero, dC, int(n)));
        OK(cudaEventRecord(e1));
        OK(cudaEventSynchronize(e1));
        OK(cudaEventElapsedTime(&t, e0, e1));
        if (r >= 0) times.push_back(t);
      }
      cublasDestroy(h);
    }

    fprintf(fe, "%d,%lld,%s,%d,%d,%d,%d,%s,%zu,%.4f,%.4f,%.4f,",
            proc, (long long)n, cs.name.c_str(), actual_s, actual_strassen,
            cs.group, cs.group_n, bit_exact.c_str(), ws_bytes,
            quantile_ms(times, 0.5), quantile_ms(times, 0.1), quantile_ms(times, 0.9));
    for (size_t r = 0; r < times.size(); ++r)
      fprintf(fe, "%s%.4f", r ? " " : "", times[r]);
    fprintf(fe, "\n");
    fflush(fe);
  }
  fclose(fe);
  fclose(fs);
  cudaFree(dA);
  cudaFree(dB);
  cudaFree(dC);
  return 0;
}
