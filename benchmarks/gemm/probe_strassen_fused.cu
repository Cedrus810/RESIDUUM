// Classic against fused Strassen-Winograd: encode A and B, products, CRT + RNE.
// The scan is common and left out. C must be bitwise equal.
// Usage: probe_strassen_fused N [seconds] [s]
#include "../common/quiet_gpu.h"
#include "arithmetic/bounds/plan_bits.h"
#include "kernels/sm120/crt_v0/crt_pack.h"
#include "kernels/sm120/encode/encode.h"
#include "kernels/sm120/int8_gemm/modgemm.h"
#include "kernels/sm120/strassen/strassen.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <thread>
#include <vector>
using namespace residuum;
using namespace residuum::arith;
#define OK(x)                                                                  \
  do {                                                                         \
    if (int e_ = int(x)) {                                                     \
      fprintf(stderr, "%s:%d rc=%d %s\n", __FILE__, __LINE__, e_, #x);         \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)
template <class T> T *dalloc(size_t bytes) {
  void *x;
  OK(cudaMalloc(&x, bytes));
  return static_cast<T *>(x);
}
int main(int argc, char **argv) {
  const int64_t N = argc > 1 ? atoll(argv[1]) : 8192;
  const double seconds = argc > 2 ? atof(argv[2]) : 0.6;
  const int S = argc > 3 ? atoi(argv[3]) : 16;
  const basis::Table &t = *find_basis(S);
  const BitBudget q = plan_bits(t, N);
  const size_t e = size_t(N) * size_t(N), planes = e * size_t(S);
  double *X[2], *C;
  int32_t *ex[2];
  {
    auto *exact = dalloc<uint8_t>(size_t(N));
    auto *u = dalloc<uint32_t>(64);
    std::vector<double> host(e);
    for (int w : {0, 1}) {
      std::vector<std::thread> pool;
      for (int64_t c = 0; c < 20; ++c)
        pool.emplace_back([&, c] {
          for (int64_t j = c; j < N; j += 20) {
            std::mt19937_64 rng(uint64_t(j * 2 + w));
            std::uniform_real_distribution<double> d(-1, 1);
            for (int64_t i = 0; i < N; ++i)
              host[size_t(j * N + i)] = d(rng);
          }
        });
      for (auto &x : pool)
        x.join();
      X[w] = dalloc<double>(e * 8);
      ex[w] = dalloc<int32_t>(size_t(N) * 4);
      OK(cudaMemcpy(X[w], host.data(), e * 8, cudaMemcpyHostToDevice));
      OK(sm120::scan_matrix(nullptr, w, N, N, X[w], N, w ? q.qb : q.qa,
                            {ex[w], exact, u, u + 8}));
    }
    OK(cudaDeviceSynchronize());
    OK(cudaFree(exact));
    OK(cudaFree(u));
  }
  C = dalloc<double>(e * 8);
  int chunk[24];
  for (int l = 0; l < S; ++l)
    chunk[l] = int(t.safe_k[l]) / 64 * 64;

  struct Step {
    const char *name;
    std::function<void()> call;
  };
  // Whole chain back to back, first third dropped; then one pass with a timer
  // around every step.
  auto run = [&](const char *name, const std::vector<Step> &steps) {
    cudaEvent_t a, b;
    OK(cudaEventCreate(&a));
    OK(cudaEventCreate(&b));
    auto timed = [&](const std::function<void()> &call) {
      OK(cudaEventRecord(a));
      call();
      OK(cudaEventRecord(b));
      OK(cudaEventSynchronize(b));
      float x;
      OK(cudaEventElapsedTime(&x, a, b));
      return x;
    };
    auto all = [&] {
      for (auto &x : steps)
        x.call();
    };
    auto [ms, parts] = on_quiet_gpu([&] {
    all();
    std::vector<float> ms, parts;
    const auto t0 = std::chrono::steady_clock::now();
    while (ms.size() < 6 ||
           std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
                   .count() < seconds)
      ms.push_back(timed(all));
    for (auto &x : steps)
      parts.push_back(timed(x.call));
    return std::pair(ms, parts);
    });
    ms.erase(ms.begin(), ms.begin() + long(ms.size() / 3));
    std::sort(ms.begin(), ms.end());
    const float med = ms[ms.size() / 2];
    printf("  %-9s %8.3f ms [%8.3f %8.3f] n=%zu |", name, med, ms[ms.size() / 10],
           ms[ms.size() - 1 - ms.size() / 10], ms.size());
    for (size_t i = 0; i < steps.size(); ++i)
      printf(" %s %.2f", steps[i].name, parts[i]);
    printf("\n");
    fflush(stdout);
    OK(cudaEventDestroy(a));
    OK(cudaEventDestroy(b));
    return med;
  };
  printf("N=%lld s=%d\n", (long long)N, S);
  std::vector<double> want(e), got(e);
  auto measure = [&](bool fast) {
    const size_t bytes = fast ? planes / 4 * 7 : planes;
    auto *A = dalloc<int8_t>(bytes), *B = dalloc<int8_t>(bytes);
    auto *R = dalloc<uint8_t>(bytes);
    const int64_t h = N / 2;
    namespace w = sm120::strassen;
    float ms;
    if (fast)
      ms = run("strassen",
               {{"encA", [&] { OK(w::encode(nullptr, t, false, true, N, N, h, h, X[0], N, ex[0], A)); }},
                {"encB", [&] { OK(w::encode(nullptr, t, true, false, N, N, h, h, X[1], N, ex[1], B)); }},
                {"mul", [&] { OK(w::products(nullptr, t, chunk, h, h, h, A, B, R)); }},
                {"crt", [&] { OK(w::crt(nullptr, t, N, N, h, h, R, ex[0], ex[1], C, N)); }}});
    else
      ms = run("classic",
               {{"encA", [&] { OK(sm120::encode_matrix_a_rowmajor(nullptr, t, N, N, X[0], N, ex[0], A)); }},
                {"encB", [&] { OK(sm120::encode_matrix(nullptr, 1, t, N, N, X[1], N, ex[1], B)); }},
                {"mul", [&] { OK(sm120::modgemm_tn_batched(nullptr, S, t.moduli, chunk, N, N, N, A, B, R, N)); }},
                {"crt", [&] { OK(sm120::crt_pack(nullptr, t, N, N, R, ex[0], ex[1], C, N)); }}});
    OK(cudaMemcpy((fast ? got : want).data(), C, e * 8, cudaMemcpyDeviceToHost));
    OK(cudaFree(A));
    OK(cudaFree(B));
    OK(cudaFree(R));
    return ms;
  };
  const float c1 = measure(false);
  OK(cudaMemset(C, 0xff, e * 8));
  const float f = measure(true), c2 = measure(false);
  const bool same = !std::memcmp(want.data(), got.data(), e * 8);
  const float c = std::min(c1, c2);
  printf("  strassen %+.3f ms (%+.1f%%) against the faster classic run; C %s\n",
         f - c, 100 * (c / f - 1), same ? "same" : "WRONG");
  return !same;
}
