// Contract-mode dgemm against native cuBLAS, cuBLAS FP64 emulation and the
// fixed s = 16 path: same data, same CUDA-event timing around the whole call
// (host planning included), sampled accuracy of every output. CSV on stdout.
#include "../common/matrices.h"
#include "../common/quiet_gpu.h"
#include "blas/gemm/dgemm.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cublas_v2.h>
#include <functional>
#include <vector>
using namespace residuum;
using namespace residuum::blas;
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

// Optional arguments: matrix size and distribution index, to run one case.
int main(int argc, char **argv) {
  const int64_t only_n = argc > 1 ? atoll(argv[1]) : 0;
  const int only_d = argc > 2 ? atoi(argv[2]) : -1;
  cublasHandle_t nat, emu;
  OK(cublasCreate(&nat));
  OK(cublasSetMathMode(nat, CUBLAS_DEFAULT_MATH));
  OK(cublasCreate(&emu));
  OK(cublasSetMathMode(emu, CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH));
  OK(cublasSetEmulationStrategy(emu, CUBLAS_EMULATION_STRATEGY_EAGER));
  int version = 0;
  OK(cublasGetVersion(nat, &version));
  fprintf(stderr, "cuBLAS %d\n", version);
  NativeBlas *fallback;
  OK(native_create(&fallback, 0));
  M1Workspace ws;
  cudaEvent_t e0, e1;
  OK(cudaEventCreate(&e0));
  OK(cudaEventCreate(&e1));
  printf("dist,n,method,path,s,reps,ms_median,ms_p10,ms_p90,eff_tflops,max_ulp,"
         "max_e_elem\n");
  for (int64_t n : {2048, 4096, 8192, 16384}) // 16384 only on request
    for (int d = 0; d < 4; ++d) {
      if ((only_n ? n != only_n : n > 8192) || (only_d >= 0 && d != only_d))
        continue;
      size_t bytes = size_t(n * n) * 8;
      std::vector<double> hA(size_t(n * n)), hB(size_t(n * n)), hC(size_t(n * n));
      fill(hA, n, d, 2 * d + 1);
      fill(hB, n, d, 2 * d + 2);
      SampleTruth truth = sample_truth(hA.data(), hB.data(), n, 1024);
      double *A, *B, *C;
      OK(cudaMalloc(&A, bytes));
      OK(cudaMalloc(&B, bytes));
      OK(cudaMalloc(&C, bytes));
      OK(cudaMemcpy(A, hA.data(), bytes, cudaMemcpyHostToDevice));
      OK(cudaMemcpy(B, hB.data(), bytes, cudaMemcpyHostToDevice));
      auto measure = [&](const char *name, const char *path, int s, int reps,
                         const std::function<void()> &call) {
        auto ms = on_quiet_gpu([&] {
        std::vector<float> ms;
        for (int r = -2; r < reps; ++r) { // two warm-up calls
          OK(cudaEventRecord(e0));
          call();
          OK(cudaEventRecord(e1));
          OK(cudaEventSynchronize(e1));
          float t;
          OK(cudaEventElapsedTime(&t, e0, e1));
          if (r >= 0)
            ms.push_back(t);
        }
        return ms;
        });
        std::sort(ms.begin(), ms.end());
        auto at = [&](double p) { return ms[size_t(std::lround(p * (reps - 1)))]; };
        double med = .5 * (ms[size_t((reps - 1) / 2)] + ms[size_t(reps / 2)]);
        OK(cudaMemcpy(hC.data(), C, bytes, cudaMemcpyDeviceToHost));
        double ulp, elem;
        sample_error(truth, hC.data(), &ulp, &elem);
        printf("%s,%lld,%s,%s,%d,%d,%.3f,%.3f,%.3f,%.2f,%.3g,%.2e\n", kDist[d],
               (long long)n, name, path, s, reps, med, at(.1), at(.9),
               2. * double(n) * double(n) * double(n) / (med * 1e9), ulp, elem);
        fflush(stdout);
      };
      const double one = 1, zero = 0;
      auto cublas = [&](cublasHandle_t h) {
        OK(cublasDgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, int(n), int(n), int(n), &one,
                       A, int(n), B, int(n), &zero, C, int(n)));
      };
      const int reps = 20, native_reps = n >= 8192 ? 3 : 10;
      measure("cublas_native", "native", 0, native_reps, [&] { cublas(nat); });
      measure("cublas_emulated", "emulated", 0, reps, [&] { cublas(emu); });
      auto ours = [&](const DgemmPlan &p, DgemmDiag *g) {
        OK(dgemm(nullptr, p, 'N', 'N', n, n, n, 1, A, n, B, n, 0, C, n, g, &ws));
      };
      measure("fixed_s16", "emulated", 16, reps, [&] { ours({}, nullptr); });
      for (Accuracy a : {Accuracy::NativeCompat, Accuracy::FastFp64}) {
        Contract c{a};
        DgemmPlan p;
        p.contract = &c;
        p.native = fallback;
        DgemmDiag g;
        ours(p, &g); // which path? (diagnostics add synchronization)
        bool native = g.path == DgemmPath::Native;
        fprintf(stderr,
                "%s n=%lld %s: s=%d strassen=%d outliers=%d windows=0x%x | scan %.2f sync %.2f "
                "product/split %.2f encode %.2f modgemm %.2f crt %.2f total %.2f ms "
                "| max l1/inf %.0f %.0f\n",
                kDist[d], (long long)n,
                a == Accuracy::FastFp64 ? "FastFp64" : "NativeCompat",
                g.kernel_plan.basis_s, g.kernel_plan.strassen, g.kernel_plan.outliers,
                g.stats.product.windows, g.stages.scan_ms, g.stages.sync_ms,
                g.product_ms, g.stages.encode_ms, g.stages.modgemm_ms,
                g.stages.crt_pack_ms, g.stages.total_ms,
                double(g.stats.a.ratio) * 0x1p-32, double(g.stats.b.ratio) * 0x1p-32);
        measure(a == Accuracy::FastFp64 ? "contract_FastFp64"
                                        : "contract_NativeCompat",
                native ? "native" : "emulated", native ? 0 : g.kernel_plan.basis_s,
                native ? native_reps : reps, [&] { ours(p, nullptr); });
      }
      cudaFree(A), cudaFree(B), cudaFree(C);
    }
  OK(native_destroy(fallback));
}
