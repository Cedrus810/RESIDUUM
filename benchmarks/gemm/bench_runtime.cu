// What the runtime modes cost: SyncPlan, FixedPlan with and without the native
// product, prepared operands, and K panels against M/N blocks at the same
// workspace. Median ms of 20 calls (native 3), default contract.
// Usage: bench_runtime N [dist] [pairs], dist 0 = uniform, 1 = normal. With pairs
// only SyncPlan against FixedPlan / prepared operands, alternating call by call, so
// that clock and temperature drift hits both sides alike.
#include "../common/quiet_gpu.h"
#include "runtime/runtime.h"
#include <algorithm>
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
int main(int argc, char **argv) {
  const int64_t n = argc > 1 ? atoll(argv[1]) : 4096;
  const int dist = argc > 2 ? atoi(argv[2]) : 0;
  const bool pairs = argc > 3;
  const size_t e = size_t(n) * size_t(n);
  double *X[2], *C;
  std::vector<double> host(e);
  for (int w : {0, 1}) {
    std::vector<std::thread> pool;
    for (int64_t c = 0; c < 20; ++c)
      pool.emplace_back([&, c] {
        for (int64_t j = c; j < n; j += 20) {
          std::mt19937_64 rng(uint64_t(2 * j + w));
          std::uniform_real_distribution<double> u(-1, 1);
          std::normal_distribution<double> g;
          for (int64_t i = 0; i < n; ++i)
            host[size_t(j * n + i)] = dist ? g(rng) : u(rng);
        }
      });
    for (auto &t : pool)
      t.join();
    OK(cudaMalloc(&X[w], e * 8));
    OK(cudaMemcpy(X[w], host.data(), e * 8, cudaMemcpyHostToDevice));
  }
  OK(cudaMalloc(&C, e * 8));
  Handle *h;
  OK(create(&h));
  cudaEvent_t a, b;
  OK(cudaEventCreate(&a));
  OK(cudaEventCreate(&b));
  auto time = [&](const std::function<void()> &call, int reps) {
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
    return ms[ms.size() / 2];
  };
  double base = 0;
  auto show = [&](const char *name, const Contract &c, const Options &o, int reps = 20) {
    const double ms = time([&] {
      OK(dgemm(h, nullptr, c, 'N', 'N', n, n, n, 1, X[0], n, X[1], n, 0, C, n, o));
    }, reps);
    Diagnostics d;
    OK(diagnostics(h, &d));
    base = base ? base : ms;
    printf("%-26s %9.3f ms %+6.1f%% %6.2f TFLOP/s | s=%d strassen=%d block %lldx%lldx%lld "
           "ws %.0f MiB | scan %.2f sync %.2f product %.2f encode %.2f mul %.2f crt %.2f native %.2f\n",
           name, ms, 100 * (ms / base - 1), 2e-9 * double(n) * double(n) * double(n) / ms,
           d.plan.basis_s, d.plan.strassen, (long long)d.plan.block_m,
           (long long)d.plan.block_n, (long long)d.plan.block_k,
           double(d.workspace_bytes) / 1048576, d.ms[int(Stage::Scan)], d.ms[int(Stage::Sync)],
           d.ms[int(Stage::Product)], d.ms[int(Stage::Encode)], d.ms[int(Stage::Modgemm)],
           d.ms[int(Stage::Crt)], d.ms[int(Stage::Native)]);
    fflush(stdout);
  };
  printf("n=%lld %s\n", (long long)n, dist ? "normal" : "uniform");
  const Contract c{};
  auto versus = [&](const char *name, const Options &o) {
    auto ms = on_quiet_gpu([&] {
      std::vector<float> v[2];
      for (int i = -6; i < 60; ++i) {
        float t;
        OK(cudaEventRecord(a));
        OK(dgemm(h, nullptr, c, 'N', 'N', n, n, n, 1, X[0], n, X[1], n, 0, C, n,
                 i & 1 ? o : Options{}));
        OK(cudaEventRecord(b));
        OK(cudaEventSynchronize(b));
        OK(cudaEventElapsedTime(&t, a, b));
        if (i >= 0)
          v[i & 1].push_back(t);
      }
      for (auto &x : v)
        std::sort(x.begin(), x.end());
      return std::pair(v[0][15], v[1][15]);
    });
    printf("%-26s %9.3f ms, sync %9.3f ms, %+.1f%% time\n", name, ms.second, ms.first,
           100. * (ms.second / ms.first - 1));
    fflush(stdout);
  };
  if (!pairs)
    show("sync", c, {});
  else
    OK(dgemm(h, nullptr, c, 'N', 'N', n, n, n, 1, X[0], n, X[1], n, 0, C, n));
  dispatch::KernelPlan plan;
  OK(plan_info(h, &plan));
  Options o;
  o.fixed = &plan;
  o.allow_native = false;
  pairs ? versus("fixed, no native", o) : show("fixed, no native", c, o);
  o.allow_native = true;
  if (!pairs)
    show("fixed, native every time", c, o, 3);
  Prepared *pa, *pb;
  OK(prepare(h, nullptr, c, Role::A, 'N', n, n, X[0], n, &pa));
  OK(prepare(h, nullptr, c, Role::B, 'N', n, n, X[1], n, &pb));
  printf("  prepared: s=%d q=%d, %.0f MiB each\n", pa->s, pa->q, double(pa->bytes) / 1048576);
  o = {};
  o.a = pa;
  pairs ? versus("prepared A", o) : show("prepared A", c, o);
  o.b = pb;
  pairs ? versus("prepared A and B", o) : show("prepared A and B", c, o);
  OK(release(pa));
  OK(release(pb));
  if (pairs)
    return destroy(h);
  // The same budget spent on K panels and on M/N blocks.
  for (int div : {2, 4, 8}) {
    o = {};
    o.panel_k = n / div;
    show("K panels", c, o);
    OK(plan_info(h, &plan));
    Contract limit = c;
    limit.workspace_limit = plan.workspace_bytes;
    show("M/N blocks, same limit", limit, {});
  }
  OK(destroy(h));
}
