// Time of scan_side_stats per side: rows of column-major X (which = 0, strided)
// and columns (which = 1, contiguous), against the time to read X twice.
#include "../common/quiet_gpu.h"
#include "dispatcher/features/scan_stats.h"
#include <algorithm>
#include <random>
using namespace residuum::dispatch;
#define OK(x)                                                                  \
  do {                                                                         \
    if (int e_ = int(x)) {                                                     \
      fprintf(stderr, "%s:%d rc=%d %s\n", __FILE__, __LINE__, e_, #x);         \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)
int main(int argc, char **argv) {
  cudaEvent_t a, b;
  OK(cudaEventCreate(&a));
  OK(cudaEventCreate(&b));
  for (int64_t n : {2048, 4096, 8192}) {
    std::vector<double> h(size_t(n * n));
    std::mt19937_64 rng(7);
    std::uniform_real_distribution<double> d(-1, 1);
    for (auto &x : h)
      x = d(rng);
    double *X;
    VecNorm *norms, *parts;
    SideStats *side;
    OK(cudaMalloc(&X, h.size() * 8));
    OK(cudaMalloc(&norms, size_t(n) * sizeof(VecNorm)));
    OK(cudaMalloc(&parts, size_t(row_parts(n, n)) * sizeof(VecNorm)));
    OK(cudaMalloc(&side, sizeof(SideStats)));
    OK(cudaMemset(side, 0, sizeof(SideStats)));
    OK(cudaMemcpy(X, h.data(), h.size() * 8, cudaMemcpyHostToDevice));
    for (int which : {0, 1}) {
      auto ms = on_quiet_gpu([&] {
        std::vector<float> ms;
        for (int i = 0; i < 300; ++i) {
          OK(cudaEventRecord(a));
          OK(scan_side_stats(nullptr, which, n, n, X, n, norms, side, parts));
          OK(cudaEventRecord(b));
          OK(cudaEventSynchronize(b));
          float t;
          OK(cudaEventElapsedTime(&t, a, b));
          ms.push_back(t);
        }
        return ms;
      });
      std::sort(ms.begin(), ms.end());
      const double med = ms[ms.size() / 2];
      printf("n=%lld which=%d %.3f ms, %.0f GB/s for one pass over X\n", (long long)n,
             which, med, double(n * n) * 8 / med * 1e-6);
      fflush(stdout);
    }
    OK(cudaFree(X));
    OK(cudaFree(norms));
    OK(cudaFree(parts));
    OK(cudaFree(side));
  }
}
