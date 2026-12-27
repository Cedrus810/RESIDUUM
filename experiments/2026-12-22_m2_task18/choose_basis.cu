// Basis chosen by contract-mode dgemm at real sizes. Not a benchmark.
#include "blas/gemm/dgemm.h"
#include <cmath>
#include <cstdio>
#include <random>
#include <thread>
#include <vector>
using namespace residuum;
using namespace residuum::blas;
static void fill(std::vector<double> &x, int64_t n, int dist, int seed) {
  std::vector<std::thread> pool;
  for (int w = 0; w < 16; ++w)
    pool.emplace_back([&, w] {
      for (int64_t j = w; j < n; j += 16) {
        std::mt19937_64 rng(seed * 100003 + j);
        std::uniform_real_distribution<double> u(-1, 1);
        std::normal_distribution<double> g;
        for (int64_t i = 0; i < n; ++i)
          x[j * n + i] = dist == 0   ? u(rng)
                         : dist == 1 ? g(rng)
                                     : u(rng) * .5 * std::exp((dist == 2 ? 2 : 4) * g(rng));
      }
    });
  for (auto &t : pool)
    t.join();
}
int main() {
  const char *names[] = {"uniform", "normal", "phi=2", "phi=4"};
  M1Workspace ws;
  for (int64_t n : {2048, 8192}) {
    size_t bytes = size_t(n * n) * 8;
    double *A, *B, *C;
    if (cudaMalloc(&A, bytes) || cudaMalloc(&B, bytes) || cudaMalloc(&C, bytes))
      return 1;
    std::vector<double> h(size_t(n * n));
    for (int d = 0; d < 4; ++d) {
      fill(h, n, d, 2 * d + 1);
      cudaMemcpy(A, h.data(), bytes, cudaMemcpyHostToDevice);
      fill(h, n, d, 2 * d + 2);
      cudaMemcpy(B, h.data(), bytes, cudaMemcpyHostToDevice);
      for (Accuracy a : {Accuracy::NativeCompat, Accuracy::FastFp64}) {
        Contract c{a};
        DgemmPlan p;
        p.contract = &c;
        DgemmDiag g;
        int rc = dgemm(nullptr, p, 'N', 'N', n, n, n, 1.0, A, n, B, n, 0.0, C, n,
                       &g, &ws);
        if (cudaDeviceSynchronize())
          return 2;
        printf("n=%-5lld %-8s %-12s need=(%d,%d) ", (long long)n, names[d],
               a == Accuracy::FastFp64 ? "FastFp64" : "NativeCompat",
               g.stats.a.need_bits, g.stats.b.need_bits);
        if (rc == 0)
          printf("s=%d q=(%d,%d)\n", g.kernel_plan.basis_s, g.kernel_plan.qa,
                 g.kernel_plan.qb);
        else
          printf("native rc=%d reason=%d\n", rc, int(g.kernel_plan.fallback_reason));
      }
    }
    cudaFree(A), cudaFree(B), cudaFree(C);
  }
}
