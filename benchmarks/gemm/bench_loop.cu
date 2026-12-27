// Many products of one medium shape in a row, as DF-MP2 does: C = L_i L_j^T with the real
// matrices saved by experiments/2026-12-22_mid_size/dump_mp2.py.
//   bench_loop FILE [vectors] [k]      default 864 2176
// Per method: wall time per call of a loop over all pairs, waiting only at its end, and the
// time of a call that is waited for. Ours also: stages (GPU events), plans, checksum of all C.
// Then the accuracy of every method on every pair: 1024 elements each, contract ratio as in
// docs/bench_protocol.md section 2.
#include "../common/protocol.h"
#include "../common/quiet_gpu.h"
#include "../common/sample_error.h"
#include "runtime/runtime.h"
#include <algorithm>
#include <cublas_v2.h>
#include <functional>
#include <gemmul8.hpp>
#include <map>
using namespace residuum;
#define OK(x)                                                                  \
  do {                                                                         \
    if (int rc_ = int(x)) {                                                    \
      fprintf(stderr, "%s:%d rc=%d: %s\n", __FILE__, __LINE__, rc_, #x);       \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)
static double now() {
  return std::chrono::duration<double, std::milli>(
             std::chrono::steady_clock::now().time_since_epoch()).count();
}
int main(int argc, char **argv) {
  const int64_t n = argc > 2 ? atoll(argv[2]) : 864, k = argc > 3 ? atoll(argv[3]) : 2176;
  constexpr int kMats = 8, kPairs = kMats * kMats, kLoops = 20;
  std::vector<double> host(size_t(kMats * n * k));
  FILE *f = fopen(argv[1], "rb");
  if (!f || fread(host.data(), 8, host.size(), f) != host.size())
    return fprintf(stderr, "cannot read %s\n", argv[1]), 1;
  fclose(f);
  double *L, *C;
  OK(cudaMalloc(&L, host.size() * 8));
  OK(cudaMalloc(&C, size_t(n * n) * 8));
  OK(cudaMemcpy(L, host.data(), host.size() * 8, cudaMemcpyHostToDevice));
  runtime::Handle *h;
  OK(runtime::create(&h));
  cublasHandle_t nat, emu, g8;
  for (auto *q : {&nat, &emu, &g8})
    OK(cublasCreate(q));
  OK(cublasSetMathMode(nat, CUBLAS_DEFAULT_MATH));
  OK(cublasSetMathMode(emu, CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH));
  void *g8_blas, *work;
  OK(cudaMalloc(&g8_blas, size_t(32) << 20));
  OK(cublasSetWorkspace(g8, g8_blas, size_t(32) << 20));
  const double one = 1, zero = 0;
  auto at = [&](int i) { return L + int64_t(i) * n * k; };
  constexpr auto T = CUBLAS_OP_T, N = CUBLAS_OP_N;
  auto gemmul8 = [&](int i, int j, int moduli, void *w) {
    return gemmul8::gemm<gemmul8::Backend::INT8>(g8, T, N, size_t(n), size_t(n), size_t(k), &one, at(i),
                                                 size_t(k), at(j), size_t(k), &zero, C, size_t(n),
                                                 moduli, true, w);
  };
  OK(cudaMalloc(&work, size_t(gemmul8(0, 0, 20, nullptr)[0])));
  auto ours = [&](int i, int j) {
    OK(runtime::dgemm(h, nullptr, {}, 'T', 'N', n, n, k, 1, at(i), k, at(j), k, 0, C, n));
  };
  auto cublas = [&](cublasHandle_t q, int i, int j) {
    OK(cublasDgemm(q, T, N, int(n), int(n), int(k), &one, at(i), int(k), at(j), int(k), &zero, C, int(n)));
  };
  auto time = [&](const char *name, const std::function<void(int, int)> &call) {
    std::vector<double> loop, single;
    on_quiet_gpu([&] {
      loop.clear(), single.clear();
      for (int r = -1; r < kLoops; ++r) {
        OK(cudaDeviceSynchronize());
        const double t = now();
        for (int p = 0; p < kPairs; ++p)
          call(p / kMats, p % kMats);
        OK(cudaDeviceSynchronize());
        if (r >= 0)
          loop.push_back((now() - t) / kPairs);
      }
      for (int p = 0; p < kPairs; ++p) {
        const double t = now();
        call(p / kMats, p % kMats);
        OK(cudaDeviceSynchronize());
        single.push_back(now() - t);
      }
      return 0;
    });
    std::sort(loop.begin(), loop.end());
    std::sort(single.begin(), single.end());
    printf("%-22s loop %.4f ms (%.4f - %.4f)   single %.4f ms   p10 %.4f p90 %.4f\n", name,
           .5 * (loop[kLoops / 2 - 1] + loop[kLoops / 2]), loop[0], loop[kLoops - 1],
           single[kPairs / 2], loop[kLoops / 10], loop[kLoops - 1 - kLoops / 10]);
    fflush(stdout);
  };
  printf("%lld x %lld x %lld, %d pairs, cuBLAS %s\n", (long long)n, (long long)n, (long long)k,
         kPairs, protocol::cublas_version(nat).c_str());
  time("residuum", ours);
  time("gemmul8 20 moduli", [&](int i, int j) { gemmul8(i, j, 20, work); });
  time("gemmul8 15 moduli", [&](int i, int j) { gemmul8(i, j, 15, work); });
  time("cublas emulated", [&](int i, int j) { cublas(emu, i, j); });
  time("cublas native", [&](int i, int j) { cublas(nat, i, j); });
  // Stages; the calls are waited for one by one.
  double sum[int(runtime::Stage::Count)] = {};
  std::map<std::string, int> plans;
  uint64_t check = 0;
  std::vector<uint64_t> c(size_t(n * n));
  for (int p = 0; p < kPairs; ++p) {
    ours(p / kMats, p % kMats);
    runtime::Diagnostics d;
    OK(runtime::diagnostics(h, &d));
    for (int s = 0; s < int(runtime::Stage::Count); ++s)
      sum[s] += d.ms[s] / kPairs;
    char key[64];
    snprintf(key, sizeof key, "s=%d outliers=%d windows=0x%x%s", d.plan.basis_s, d.plan.outliers,
             d.plan.windows, d.path == blas::DgemmPath::Emulated ? "" : " NATIVE");
    ++plans[key];
    OK(cudaMemcpy(c.data(), C, c.size() * 8, cudaMemcpyDeviceToHost));
    for (uint64_t x : c)
      check = (check ^ x) * 0x100000001b3ull;
  }
  using runtime::Stage;
  printf("stages us: scan %.0f sync %.0f product %.0f encode %.0f modgemm %.0f crt %.0f total %.0f\n",
         1e3 * sum[int(Stage::Scan)], 1e3 * sum[int(Stage::Sync)], 1e3 * sum[int(Stage::Product)],
         1e3 * sum[int(Stage::Encode)], 1e3 * sum[int(Stage::Modgemm)], 1e3 * sum[int(Stage::Crt)],
         1e3 * sum[int(Stage::Total)]);
  for (auto &[key, count] : plans)
    printf("%3d x %s\n", count, key.c_str());
  printf("checksum %016llx\n", (unsigned long long)check);
  // op(A)(i, h) = A[i * k + h], op(B)(h, j) = B[h + j * k]
  std::vector<SampleTruth> truth;
  for (int p = 0; p < kPairs; ++p)
    truth.push_back(sample_truth(host.data() + int64_t(p / kMats) * n * k, k, 1,
                                 host.data() + int64_t(p % kMats) * n * k, 1, k, n, n, k, 1024));
  std::vector<double> hC(size_t(n * n));
  auto accuracy = [&](const char *name, const std::function<void(int, int)> &call) {
    double ratio = 0, ulp = 0, elem = 0;
    int broken = 0;
    for (int p = 0; p < kPairs; ++p) {
      OK(cudaMemset(C, 0xff, hC.size() * 8)); // NaN: nothing is left from the last method
      call(p / kMats, p % kMats);
      OK(cudaDeviceSynchronize());
      OK(cudaMemcpy(hC.data(), C, hC.size() * 8, cudaMemcpyDeviceToHost));
      const double x = sample_contract(truth[size_t(p)], hC.data());
      double u, e;
      sample_error(truth[size_t(p)], hC.data(), &u, &e);
      ratio = std::max(ratio, x), ulp = std::max(ulp, u), elem = std::max(elem, e);
      broken += x > 1;
    }
    printf("accuracy %-22s contract ratio %.4g   pairs beyond the contract %d/%d   "
           "max ulp %.3g   max e_elem %.3e\n", name, ratio, broken, kPairs, ulp, elem);
    fflush(stdout);
  };
  accuracy("residuum", ours);
  for (int moduli = 14; moduli <= 20; ++moduli)
    accuracy(("gemmul8 " + std::to_string(moduli) + " moduli").c_str(),
             [&](int i, int j) { gemmul8(i, j, moduli, work); });
  accuracy("cublas emulated", [&](int i, int j) { cublas(emu, i, j); });
  accuracy("cublas native", [&](int i, int j) { cublas(nat, i, j); });
  for (cublasHandle_t q : {emu, nat}) {
    const int bits = protocol::mantissa_bits(q, [&] { cublas(q, 0, 0); return 0; });
    printf("cublas %s, first pair: %s mantissa bits\n", q == emu ? "emulated" : "native",
           protocol::bits_text(bits).c_str());
  }
  OK(runtime::destroy(h));
}
