// Encoder with 16-byte stores against the one with 1-byte stores (planes off by one byte
// take the latter), and the column scan. us, median of 30, GPU events. M x K = 864 x 2176
// is one operand of the DF-MP2 products. "shared": do not wait for a quiet GPU.
#include "../common/quiet_gpu.h"
#include "dispatcher/features/scan_stats.h"
#include "kernels/sm120/encode/encode.h"
#include <algorithm>
#include <cstring>
#include <functional>
#include <random>
using namespace residuum;
#define OK(x) do { if (int r_ = int(x)) { fprintf(stderr, "%d: rc=%d %s\n", __LINE__, r_, #x); exit(1); } } while (0)
int main(int argc, char **argv) {
  const bool shared = argc > 1 && !std::strcmp(argv[1], "shared");
  cudaEvent_t e0, e1;
  OK(cudaEventCreate(&e0));
  OK(cudaEventCreate(&e1));
  auto time = [&](const std::function<int()> &f) {
    auto run = [&] {
      std::vector<float> v;
      for (int i = -3; i < 30; ++i) {
        float t;
        OK(cudaEventRecord(e0));
        OK(f());
        OK(cudaEventRecord(e1));
        OK(cudaEventSynchronize(e1));
        OK(cudaEventElapsedTime(&t, e0, e1));
        if (i >= 0)
          v.push_back(t * 1000);
      }
      std::sort(v.begin(), v.end());
      return double(v[v.size() / 2]);
    };
    return shared ? run() : on_quiet_gpu(run);
  };
  printf("m,k,s,columns_1byte,columns_16byte,rows_1byte,rows_16byte,scan_columns\n");
  for (auto [m, k] : {std::pair<int64_t, int64_t>{864, 2176}, {512, 512}, {2048, 2048}, {4096, 4096}})
    for (int s : {16, 20, 24}) {
      const auto &t = *arith::find_basis(s);
      std::vector<double> h(size_t(m * k));
      std::mt19937_64 rng(1);
      std::uniform_real_distribution<double> u(-1, 1);
      for (double &x : h)
        x = u(rng);
      const std::vector<int32_t> e(size_t(m), s == 16 ? -56 : s == 20 ? -71 : -86);
      double *X;
      int32_t *exp;
      int8_t *P;
      dispatch::VecNorm *norms;
      dispatch::SideStats *side;
      OK(cudaMalloc(&X, h.size() * 8));
      OK(cudaMalloc(&exp, e.size() * 4));
      OK(cudaMalloc(&P, h.size() * size_t(s) + 16));
      OK(cudaMalloc(&norms, size_t(m) * sizeof(*norms)));
      OK(cudaMalloc(&side, sizeof(*side)));
      OK(cudaMemcpy(X, h.data(), h.size() * 8, cudaMemcpyHostToDevice));
      OK(cudaMemcpy(exp, e.data(), e.size() * 4, cudaMemcpyHostToDevice));
      double v[5];
      for (int off : {1, 0}) {
        v[1 - off] = time([&] { return sm120::encode_matrix(nullptr, 1, t, k, m, X, k, exp, P + off, 0, -e[0]); });
        v[3 - off] = time([&] { return sm120::encode_matrix_a_rowmajor(nullptr, t, m, k, X, m, exp, P + off, 0, -e[0]); });
      }
      v[4] = time([&] { return dispatch::scan_side_stats(nullptr, 1, k, m, X, k, norms, side, norms); });
      printf("%lld,%lld,%d,%.1f,%.1f,%.1f,%.1f,%.1f\n", (long long)m, (long long)k, s, v[0], v[1], v[2], v[3], v[4]);
      fflush(stdout);
      for (void *p : {(void *)X, (void *)exp, (void *)P, (void *)norms, (void *)side})
        cudaFree(p);
    }
}
