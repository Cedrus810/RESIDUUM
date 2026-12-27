// Blocks of 128 against 256 rows: the modular product of 20 planes and the |A||B| scan,
// square M = N, K = argv[1] (2176). ms, minimum of 15 with waiting. Also: same bits.
#include "../common/quiet_gpu.h"
#include "dispatcher/features/product_stats.h"
#include "dispatcher/features/scan_stats.h"
#include "kernels/sm120/int8_gemm/modgemm.h"
#include "kernels/sm120/int8_gemm/modgemm_tma.cuh"
#include <chrono>
#include <cstdio>
#include <cstring>
#include <vector>
using namespace residuum;
#define OK(x) do { if (int r_ = int(x)) { fprintf(stderr, "%d: rc=%d %s\n", __LINE__, r_, #x); exit(1); } } while (0)
template <class F> static double best(F f) {
  double t = 1e9;
  for (int i = 0; i < 15; ++i) {
    OK(cudaDeviceSynchronize());
    auto a = std::chrono::steady_clock::now();
    f();
    OK(cudaDeviceSynchronize());
    t = std::min(t, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count());
  }
  return t;
}
int main(int argc, char **argv) {
  using namespace dispatch;
  const int64_t k = argc > 1 ? atoll(argv[1]) : 2176, most = 4096;
  constexpr int s = 20;
  uint32_t mod[s];
  int chunk[s];
  for (int i = 0; i < s; ++i)
    mod[i] = 255 - 2 * uint32_t(i), chunk[i] = 131072; // bits only, no CRT
  const size_t plane = size_t(most * k), out = size_t(most * most);
  std::vector<double> host(plane);
  for (size_t i = 0; i < plane; ++i)
    host[i] = double((i * 2654435761u) % 1000003) / 1000003 - 0.5;
  double *X;
  int8_t *P;
  uint8_t *R;
  void *scratch;
  VecNorm *na, *nb, *parts;
  SideStats *side;
  ProductStats *ps;
  OK(cudaMalloc(&X, plane * 8));
  OK(cudaMalloc(&P, plane * s));
  OK(cudaMalloc(&R, out * s));
  OK(cudaMalloc(&scratch, size_t(product_scratch_bytes(most, most, k))));
  OK(cudaMalloc(&na, most * sizeof(VecNorm)));
  OK(cudaMalloc(&nb, most * sizeof(VecNorm)));
  OK(cudaMalloc(&parts, size_t(row_parts(most, k)) * sizeof(VecNorm)));
  OK(cudaMalloc(&side, 2 * sizeof(SideStats)));
  OK(cudaMalloc(&ps, sizeof(ProductStats)));
  OK(cudaMemcpy(X, host.data(), plane * 8, cudaMemcpyHostToDevice));
  { // any bytes in [-90, 90]
    std::vector<int8_t> r(plane * s);
    uint64_t x = 1;
    for (auto &v : r)
      x = x * 6364136223846793005u + 1442695040888963407u, v = int8_t(int((x >> 40) % 181) - 90);
    OK(cudaMemcpy(P, r.data(), r.size(), cudaMemcpyHostToDevice));
  }
  printf("M = N, K = %lld, s = %d, ms\nM,modgemm_256,modgemm_128,ratio,scan_256,scan_128,ratio\n",
         (long long)k, s);
  for (int64_t m : {192, 256, 320, 384, 512, 640, 768, 864, 944, 1024, 1152, 1280, 1536, 1792, 2048, 2560, 3072, 4096}) {
    OK(scan_side_stats(nullptr, 1, k, m, X, k, na, side, parts));
    OK(scan_side_stats(nullptr, 1, k, m, X, k, nb, side + 1, parts));
    double t[2][2];
    std::vector<uint8_t> bits[2];
    ProductStats st[2];
    for (int v : {0, 1}) {
      sm120::tma::forced_rows = v ? 128 : 256;
      t[0][v] = on_quiet_gpu([&] { return best([&] {
        OK(sm120::modgemm_tn_batched(nullptr, s, mod, chunk, m, m, k, P, P, R, m)); }); });
      bits[v].resize(size_t(m * m) * s);
      OK(cudaMemcpy(bits[v].data(), R, bits[v].size(), cudaMemcpyDeviceToHost));
      t[1][v] = on_quiet_gpu([&] { return best([&] {
        OK(scan_product_stats(nullptr, 1, 0, m, m, k, X, k, X, k, na, nb, 1, 0, scratch, ps)); }); });
      OK(cudaMemcpy(&st[v], ps, sizeof(*ps), cudaMemcpyDeviceToHost));
    }
    const bool same = bits[0] == bits[1] && !memcmp(&st[0], &st[1], sizeof(ProductStats));
    printf("%lld,%.4f,%.4f,%.3f,%.4f,%.4f,%.3f%s\n", (long long)m, t[0][0], t[0][1], t[0][1] / t[0][0],
           t[1][0], t[1][1], t[1][1] / t[1][0], same ? "" : " DIFFERENT");
    fflush(stdout);
    OK(!same);
  }
}
