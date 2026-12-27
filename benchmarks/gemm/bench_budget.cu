// The three budgets (runtime::Budget): time, workspace, and how long one modular product keeps
// the GPU, the longest kind of kernel.   bench_budget M N K [distribution]
#include "../common/matrices.h"
#include "../common/protocol.h"
#include "runtime/runtime.h"
#include <algorithm>
using namespace residuum;
#define OK(x)                                                                  \
  do {                                                                         \
    if (int rc_ = int(x)) {                                                    \
      fprintf(stderr, "%s:%d rc=%d: %s\n", __FILE__, __LINE__, rc_, #x);       \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)
int main(int argc, char **argv) {
  if (argc < 4)
    return fprintf(stderr, "bench_budget M N K [distribution]\n"), 2;
  const int64_t m = atoll(argv[1]), n = atoll(argv[2]), k = atoll(argv[3]);
  const int d = argc > 4 ? atoi(argv[4]) : 0;
  std::vector<double> x;
  double *A, *B, *C;
  const auto put = [&](int64_t rows, int64_t cols, int seed) {
    double *p;
    const int64_t side = std::max(rows, cols); // fill makes square matrices
    x.resize(size_t(side * side));
    fill(x, side, d, seed);
    x.resize(size_t(rows * cols));
    OK(cudaMalloc(&p, x.size() * 8));
    OK(cudaMemcpy(p, x.data(), x.size() * 8, cudaMemcpyHostToDevice));
    return p;
  };
  A = put(m, k, 1), B = put(k, n, 2);
  OK(cudaMalloc(&C, size_t(m * n) * 8));
  runtime::Handle *h;
  OK(runtime::create(&h));
  printf("budget,m,n,k,dist,s,strassen,block_m,block_n,block_k,workspace_mib,ms_median,modgemm_ms,modgemm_launch_ms\n");
  const char *names[] = {"performance", "balanced", "background"};
  for (int b = 0; b < 3; ++b) {
    OK(runtime::set_budget(h, runtime::Budget(b)));
    double total[11], product = 0;
    for (int i = -3; i < 11; ++i) {
      OK(runtime::dgemm(h, nullptr, {}, 'N', 'N', m, n, k, 1, A, m, B, k, 0, C, m));
      runtime::Diagnostics g;
      OK(runtime::diagnostics(h, &g)); // waits
      if (i >= 0)
        total[i] = g.ms[int(runtime::Stage::Total)], product = g.ms[int(runtime::Stage::Modgemm)];
    }
    std::sort(total, total + 11);
    dispatch::KernelPlan p;
    OK(runtime::plan_info(h, &p));
    const auto parts = [](int64_t x, int64_t y) { return (x + y - 1) / y; };
    const double launches = double(parts(m, p.block_m) * parts(n, p.block_n) * parts(k, p.block_k)) *
                            (p.strassen ? double(parts(p.basis_s, p.modulus_group)) : 1);
    printf("%s,%lld,%lld,%lld,%s,%d,%d,%lld,%lld,%lld,%.0f,%.3f,%.3f,%.3f\n", names[b], (long long)m, (long long)n,
           (long long)k, kDist[d], p.basis_s, p.strassen, (long long)p.block_m, (long long)p.block_n, (long long)p.block_k,
           double(p.workspace_bytes) / (1 << 20), total[5], product, product / launches);
  }
}
