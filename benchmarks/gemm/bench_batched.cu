// Strided batches of N x N x N: ours (default contract), cuBLAS native, cuBLAS FP64
// emulation. Median of 20 calls (at least 3 for native), uniform data.
#include "../common/quiet_gpu.h"
#include "runtime/runtime.h"
#include <algorithm>
#include <cublas_v2.h>
#include <functional>
#include <random>
using namespace residuum;
using namespace residuum::runtime;
#define OK(x)                                                                  \
  do {                                                                         \
    if (int rc_ = int(x)) {                                                    \
      fprintf(stderr, "%s:%d rc=%d: %s\n", __FILE__, __LINE__, rc_, #x);       \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)
int main() {
  Handle *h;
  OK(create(&h));
  cublasHandle_t nat, emu;
  OK(cublasCreate(&nat));
  OK(cublasSetMathMode(nat, CUBLAS_DEFAULT_MATH));
  OK(cublasCreate(&emu));
  OK(cublasSetMathMode(emu, CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH));
  OK(cublasSetEmulationStrategy(emu, CUBLAS_EMULATION_STRATEGY_EAGER));
  cudaEvent_t a, b;
  OK(cudaEventCreate(&a));
  OK(cudaEventCreate(&b));
  printf("%5s %6s | %9s %9s %9s ms | %6s %6s %6s TFLOP/s | s, stages of ours\n", "N", "batch",
         "ours", "native", "emulated", "ours", "native", "emul.");
  for (auto [n, batch] : {std::pair<int64_t, int64_t>{16, 1000}, {32, 1000}, {64, 1000},
                          {128, 1000}, {256, 256}, {512, 64}, {1024, 16}, {2048, 4}}) {
    const size_t e = size_t(n * n * batch);
    std::vector<double> host(e);
    std::mt19937_64 rng(uint64_t(n) + 1);
    double *X[3];
    for (auto &x : X) {
      OK(cudaMalloc(&x, e * 8));
      if (&x == &X[2])
        break;
      for (auto &v : host)
        v = double(int64_t(rng())) * 0x1p-63; // uniform in [-1, 1)
      OK(cudaMemcpy(x, host.data(), e * 8, cudaMemcpyHostToDevice));
    }
    auto time = [&](int reps, const std::function<void()> &call) {
      auto ms = on_quiet_gpu([&] {
        std::vector<float> v;
        for (int i = -2; i < reps; ++i) {
          float t;
          OK(cudaEventRecord(a));
          call();
          OK(cudaEventRecord(b));
          OK(cudaEventSynchronize(b));
          OK(cudaEventElapsedTime(&t, a, b));
          if (i >= 0)
            v.push_back(t);
        }
        return v;
      });
      std::sort(ms.begin(), ms.end());
      return double(ms[ms.size() / 2]);
    };
    auto cublas = [&](cublasHandle_t q) {
      const double one = 1, zero = 0;
      OK(cublasDgemmStridedBatched(q, CUBLAS_OP_N, CUBLAS_OP_N, int(n), int(n), int(n), &one, X[0],
                                   int(n), n * n, X[1], int(n), n * n, &zero, X[2], int(n), n * n,
                                   int(batch)));
    };
    const double ours = time(20, [&] {
      OK(dgemm_batched(h, nullptr, {}, {'N', 'N', n, n, n, 1, {X[0], n * n}, n, {X[1], n * n}, n, 0,
                                        {X[2], n * n}, n, batch}));
    });
    Diagnostics d;
    OK(diagnostics(h, &d));
    const double native = time(n < 1024 ? 20 : 3, [&] { cublas(nat); });
    const double emulated = time(20, [&] { cublas(emu); });
    auto tf = [&, n = n, batch = batch](double ms) { return 2e-9 * double(n * n) * double(n * batch) / ms; };
    printf("%5lld %6lld | %9.3f %9.3f %9.3f    | %6.2f %6.2f %6.2f         | s=%d %s scan+pack %.3f "
           "bound %.3f encode %.3f mul %.3f crt %.3f\n",
           (long long)n, (long long)batch, ours, native, emulated, tf(ours), tf(native),
           tf(emulated), d.plan.basis_s, d.path == blas::DgemmPath::Emulated ? "" : "NATIVE",
           d.ms[int(Stage::Scan)], d.ms[int(Stage::Product)], d.ms[int(Stage::Encode)],
           d.ms[int(Stage::Modgemm)], d.ms[int(Stage::Crt)]);
    fflush(stdout);
    for (auto x : X)
      OK(cudaFree(x));
  }
  OK(destroy(h));
}
