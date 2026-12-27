// Default contract against cuBLAS native on small problems, uniform data: squares,
// low-rank updates (small K) and strided batches. CSV on stdout; tools/autotune/fit.py
// turns it into the data file of the SmallProblem rule. With such a file as argument,
// "ours" follows the rule; s = 0 marks the cases that went to native.
#include "../common/quiet_gpu.h"
#include "runtime/runtime.h"
#include <algorithm>
#include <cublas_v2.h>
#include <functional>
#include <random>
#include <residuum/version.h>
using namespace residuum;
#define OK(x)                                                                  \
  do {                                                                         \
    if (int rc_ = int(x)) {                                                    \
      fprintf(stderr, "%s:%d rc=%d: %s\n", __FILE__, __LINE__, rc_, #x);       \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)
int main(int argc, char **argv) {
  runtime::Handle *h;
  OK(runtime::create(&h));
  if (argc > 1)
    OK(runtime::load_tuning(h, argv[1]));
  cublasHandle_t nat;
  OK(cublasCreate(&nat));
  OK(cublasSetMathMode(nat, CUBLAS_DEFAULT_MATH));
  cudaEvent_t e0, e1;
  OK(cudaEventCreate(&e0));
  OK(cudaEventCreate(&e1));
  struct Case {
    int64_t m, n, k, batch;
  };
  std::vector<Case> cases;
  for (int64_t n : {64, 96, 128, 192, 256, 320, 384, 512, 768, 1024, 1536, 2048})
    cases.push_back({n, n, n, 1});
  for (int64_t n : {256, 512, 1024, 2048, 4096})
    for (int64_t k : {16, 32, 64, 128, 256, 512})
      cases.push_back({n, n, k, 1});
  for (int64_t n : {16, 32, 64, 96, 128, 192, 256, 384, 512})
    for (int64_t batch : {4, 32, 256, 1024})
      if (n * n * batch <= int64_t(1) << 26)
        cases.push_back({n, n, n, batch});
  constexpr int64_t kMax = int64_t(1) << 26; // doubles
  std::vector<double> host(kMax);
  std::mt19937_64 rng(1);
  for (auto &v : host)
    v = double(int64_t(rng())) * 0x1p-63; // uniform in [-1, 1)
  double *A, *B, *C;
  for (auto *x : {&A, &B, &C})
    OK(cudaMalloc(x, kMax * 8));
  OK(cudaMemcpy(A, host.data(), kMax * 8, cudaMemcpyHostToDevice));
  std::reverse(host.begin(), host.end());
  OK(cudaMemcpy(B, host.data(), kMax * 8, cudaMemcpyHostToDevice));
  auto median = [&](const std::function<void()> &call) {
    auto ms = on_quiet_gpu([&] {
      std::vector<float> v;
      double sum = 0;
      for (int i = -2; i < 5 || (i < 50 && sum < 100); ++i) { // 5 to 50 calls, ~100 ms
        float t;
        OK(cudaEventRecord(e0));
        call();
        OK(cudaEventRecord(e1));
        OK(cudaEventSynchronize(e1));
        OK(cudaEventElapsedTime(&t, e0, e1));
        if (i >= 0)
          v.push_back(t), sum += t;
      }
      return v;
    });
    std::sort(ms.begin(), ms.end());
    return double(ms[ms.size() / 2]);
  };
  cudaDeviceProp gpu;
  int cublas = 0, driver = 0;
  OK(cudaGetDeviceProperties(&gpu, 0));
  OK(cublasGetVersion(nat, &cublas));
  OK(cudaDriverGetVersion(&driver));
  printf("# device %s\n# version %d.%d.%d\n# cublas %d\n# driver_cuda %d\n", gpu.name,
         RESIDUUM_VERSION_MAJOR, RESIDUUM_VERSION_MINOR, RESIDUUM_VERSION_PATCH, cublas, driver);
  printf("m,n,k,batch,s,ours_ms,native_ms\n");
  for (auto [m, n, k, batch] : cases) {
    const double one = 1, zero = 0;
    const double ours = median([&, m = m, n = n, k = k, batch = batch] {
      if (batch == 1)
        OK(runtime::dgemm(h, nullptr, {}, 'N', 'N', m, n, k, 1, A, m, B, k, 0, C, m));
      else
        OK(runtime::dgemm_batched(h, nullptr, {}, {'N', 'N', m, n, k, 1, {A, m * k}, m,
                                                   {B, k * n}, k, 0, {C, m * n}, m, batch}));
    });
    dispatch::KernelPlan p;
    OK(runtime::plan_info(h, &p));
    const double native = median([&, m = m, n = n, k = k, batch = batch] {
      OK(batch == 1
             ? cublasDgemm(nat, CUBLAS_OP_N, CUBLAS_OP_N, int(m), int(n), int(k), &one, A, int(m),
                           B, int(k), &zero, C, int(m))
             : cublasDgemmStridedBatched(nat, CUBLAS_OP_N, CUBLAS_OP_N, int(m), int(n), int(k),
                                         &one, A, int(m), m * k, B, int(k), k * n, &zero, C,
                                         int(m), m * n, int(batch)));
    });
    printf("%lld,%lld,%lld,%lld,%d,%.4f,%.4f\n", (long long)m, (long long)n, (long long)k,
           (long long)batch, p.basis_s, ours, native);
    fflush(stdout);
  }
  OK(runtime::destroy(h));
}
