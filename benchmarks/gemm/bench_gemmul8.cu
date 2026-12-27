// GEMMul8 (third_party/GEMMul8, commit in its file COMMIT) against ours, cuBLAS FP64
// emulation and native: same data, same CUDA-event timing around the whole call, same
// sampled errors. GEMMul8 runs over a range of moduli, because it has no contract of
// its own: which setting is comparable is read off the errors. CSV on stdout.
// Arguments: n [distribution index].
#include "../common/matrices.h"
#include "../common/quiet_gpu.h"
#include "runtime/runtime.h"
#include <algorithm>
#include <cublasLt.h>
#include <cublas_v2.h>
#include <functional>
#include <gemmul8.hpp>
using namespace residuum;
struct SampleTruth {
  std::vector<int64_t> index;
  std::vector<__float128> value, abs_sum;
};
SampleTruth sample_truth(const double *, const double *, int64_t, int);
void sample_error(const SampleTruth &, const double *, double *, double *);
#define OK(x)                                                                  \
  do {                                                                         \
    if (int rc_ = int(x)) {                                                    \
      fprintf(stderr, "%s:%d rc=%d: %s\n", __FILE__, __LINE__, rc_, #x);       \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)
int main(int argc, char **argv) {
  const size_t n = argc > 1 ? size_t(atoll(argv[1])) : 4096;
  const int only = argc > 2 ? atoi(argv[2]) : -1;
  const size_t bytes = n * n * 8;
  runtime::Handle *h;
  OK(runtime::create(&h));
  cublasHandle_t nat, emu, g8;
  cublasLtHandle_t lt;
  for (auto *q : {&nat, &emu, &g8})
    OK(cublasCreate(q));
  OK(cublasSetMathMode(nat, CUBLAS_DEFAULT_MATH));
  OK(cublasSetMathMode(emu, CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH));
  OK(cublasSetEmulationStrategy(emu, CUBLAS_EMULATION_STRATEGY_EAGER));
  void *g8_blas; // as GEMMul8's README recommends
  OK(cudaMalloc(&g8_blas, size_t(32) << 20));
  OK(cublasSetWorkspace(g8, g8_blas, size_t(32) << 20));
  OK(cublasLtCreate(&lt));
  cudaEvent_t e0, e1;
  OK(cudaEventCreate(&e0));
  OK(cudaEventCreate(&e1));
  std::vector<double> hA(n * n), hB(n * n), hC(n * n);
  double *A, *B, *C;
  for (auto *x : {&A, &B, &C})
    OK(cudaMalloc(x, bytes));
  void *work = nullptr;
  size_t have = 0;
  const double one = 1, zero = 0;
  printf("dist,n,method,moduli,fast,ms_median,ms_min,ms_max,eff_tflops,max_ulp,max_e_elem\n");
  for (int d = 0; d < 4; ++d) {
    if (only >= 0 && d != only)
      continue;
    fill(hA, int64_t(n), d, 2 * d + 1);
    fill(hB, int64_t(n), d, 2 * d + 2);
    const SampleTruth truth = sample_truth(hA.data(), hB.data(), int64_t(n), 1024);
    OK(cudaMemcpy(A, hA.data(), bytes, cudaMemcpyHostToDevice));
    OK(cudaMemcpy(B, hB.data(), bytes, cudaMemcpyHostToDevice));
    auto measure = [&](const char *name, int moduli, bool fast, int reps,
                       const std::function<void()> &call) {
      auto ms = on_quiet_gpu([&] {
        std::vector<float> v;
        for (int r = -2; r < reps; ++r) { // two warm-up calls
          float t;
          OK(cudaEventRecord(e0));
          call();
          OK(cudaEventRecord(e1));
          OK(cudaEventSynchronize(e1));
          OK(cudaEventElapsedTime(&t, e0, e1));
          if (r >= 0)
            v.push_back(t);
        }
        return v;
      });
      std::sort(ms.begin(), ms.end());
      const double med = .5 * (ms[size_t((reps - 1) / 2)] + ms[size_t(reps / 2)]);
      OK(cudaMemcpy(hC.data(), C, bytes, cudaMemcpyDeviceToHost));
      double ulp, elem;
      sample_error(truth, hC.data(), &ulp, &elem);
      printf("%s,%zu,%s,%d,%d,%.3f,%.3f,%.3f,%.2f,%.3g,%.2e\n", kDist[d], n, name, moduli, fast,
             med, ms.front(), ms.back(), 2e-9 * double(n) * double(n) * double(n) / med, ulp,
             elem);
      fflush(stdout);
    };
    auto cublas = [&](cublasHandle_t q) {
      OK(cublasDgemm(q, CUBLAS_OP_N, CUBLAS_OP_N, int(n), int(n), int(n), &one, A, int(n), B,
                     int(n), &zero, C, int(n)));
    };
    auto g8_call = [&](bool int8, int moduli, bool fast, void *w) {
      constexpr auto N = CUBLAS_OP_N;
      return int8 ? gemmul8::gemm<gemmul8::Backend::INT8>(g8, N, N, n, n, n, &one, A, n, B, n,
                                                          &zero, C, n, moduli, fast, w)
                  : gemmul8::gemmLt<gemmul8::Backend::FP8>(lt, N, N, n, n, n, &one, A, n, B, n,
                                                           &zero, C, n, moduli, fast, w);
    };
    const int reps = 10;
    measure("cublas_native", 0, false, n >= 8192 ? 2 : 5, [&] { cublas(nat); });
    measure("cublas_emulated", 0, false, reps, [&] { cublas(emu); });
    auto ours = [&] {
      OK(runtime::dgemm(h, nullptr, {}, 'N', 'N', int64_t(n), int64_t(n), int64_t(n), 1, A,
                        int64_t(n), B, int64_t(n), 0, C, int64_t(n)));
    };
    ours();
    dispatch::KernelPlan plan;
    OK(runtime::plan_info(h, &plan));
    measure(plan.basis_s ? "residuum" : "residuum(native)", plan.basis_s, false, reps, ours);
    for (bool int8 : {true, false})
      for (int moduli = int8 ? 14 : 10; moduli <= (int8 ? 20 : 15); ++moduli)
        for (bool fast : {true, false}) {
          const size_t need = size_t(g8_call(int8, moduli, fast, nullptr)[0]);
          if (need > have) {
            OK(cudaFree(work));
            OK(cudaMalloc(&work, need));
            have = need;
          }
          measure(int8 ? "gemmul8_int8" : "gemmul8_fp8", moduli, fast, reps,
                  [&] { g8_call(int8, moduli, fast, work); });
        }
  }
  OK(runtime::destroy(h));
}
