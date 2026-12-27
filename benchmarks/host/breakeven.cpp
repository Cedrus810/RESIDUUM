// Time of cblas_dgemm on host matrices, whoever computes it. benchmarks/host/run.sh runs it
// without the preload (the CPU) and with it (the GPU, transfers included).
//   breakeven [N] > times.csv    N: only N x N x N. CBLAS = name of the function, default cblas_dgemm
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
#ifndef CBLAS
#define CBLAS cblas_dgemm
#endif
extern "C" void CBLAS(int, int, int, int, int, int, double, const double *, int, const double *, int,
                      double, double *, int);
int main(int argc, char **argv) {
  struct Shape {
    int m, n, k;
  };
  std::vector<Shape> shapes;
  for (int n : {256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096, 6144, 8192})
    shapes.push_back({n, n, n});
  for (int n : {1024, 2048, 4096, 8192})
    for (int k : {32, 128, 512})
      shapes.push_back({n, n, k});
  for (int k : {4096, 16384})
    shapes.push_back({512, 512, k}), shapes.push_back({1024, 1024, k});
  if (argc > 1)
    shapes = {{atoi(argv[1]), atoi(argv[1]), atoi(argv[1])}};
  size_t most = 0, c = 0;
  for (auto [m, n, k] : shapes)
    most = std::max(most, size_t(std::max(m, n)) * size_t(k)), c = std::max(c, size_t(m) * size_t(n));
  std::vector<double> A(most), B(most), C(c, 1.);
  uint64_t s = 1;
  for (auto *x : {&A, &B})
    for (double &v : *x) // uniform in [-1, 1)
      s = s * 6364136223846793005ull + 1442695040888963407ull, v = double(int64_t(s) >> 11) * 0x1p-52;
  printf("m,n,k,beta,reps,ms_median,ms_p10,ms_p90\n");
  for (auto [m, n, k] : shapes)
    for (double beta : {0., 1.}) {
      std::vector<double> ms;
      for (int r = -2; r < 10; ++r) { // two warm-up calls: page faults, thread pools, CUDA
        const auto t = std::chrono::steady_clock::now();
        CBLAS(102, 111, 111, m, n, k, 1e-3, A.data(), m, B.data(), k, beta, C.data(), m);
        if (r >= 0)
          ms.push_back(std::chrono::duration<double, std::milli>(
                           std::chrono::steady_clock::now() - t).count());
      }
      std::sort(ms.begin(), ms.end());
      printf("%d,%d,%d,%g,%zu,%.4f,%.4f,%.4f\n", m, n, k, beta, ms.size(), (ms[4] + ms[5]) / 2, ms[1],
             ms[8]);
      fflush(stdout);
    }
}
