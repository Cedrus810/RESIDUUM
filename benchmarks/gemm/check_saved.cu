// Which method keeps the default contract on the operands of a real program? Reads the files
// that the interposer saved (RESIDUUM_INTERPOSE_SAVE, docs/interpose.md) and computes op(A) op(B)
// with ours, cuBLAS native and emulated, and GEMMul8 INT8 with 14 to 20 moduli, fast mode.
//   check_saved call*.bin > results.csv
// Accuracy only, at 1024 sampled elements per product (docs/bench_protocol.md section 2).
// Native DGEMM does not keep this contract either, so the summary per method on stderr also
// counts the products where a method is beyond it and worse than native. No timing, so the GPU may be shared.
#include "../common/sample_error.h"
#include "runtime/runtime.h"
#include <algorithm>
#include <cstdio>
#include <cublas_v2.h>
#include <functional>
#include <gemmul8.hpp>
#include <map>
#include <string>
using namespace residuum;
#define OK(x)                                                                  \
  do {                                                                         \
    if (int rc_ = int(x)) {                                                    \
      fprintf(stderr, "%s:%d rc=%d: %s\n", __FILE__, __LINE__, rc_, #x);       \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)
struct Saved {
  long long m, n, k, batch;
  int ta, tb;
  std::vector<double> A, B;
};
static bool read(const char *path, Saved *s) {
  FILE *f = fopen(path, "rb");
  char line[256];
  bool ok = f && fgets(line, sizeof line, f) &&
            sscanf(line, "{\"m\":%lld,\"n\":%lld,\"k\":%lld,\"ta\":%d,\"tb\":%d,\"batch\":%lld}", &s->m,
                   &s->n, &s->k, &s->ta, &s->tb, &s->batch) == 6 &&
            s->m > 0 && s->n > 0 && s->k > 0;
  if (ok) {
    s->A.resize(size_t(s->m * s->k)), s->B.resize(size_t(s->n * s->k));
    ok = fread(s->A.data(), 8, s->A.size(), f) == s->A.size() &&
         fread(s->B.data(), 8, s->B.size(), f) == s->B.size() && fgetc(f) == EOF;
  }
  if (f)
    fclose(f);
  return ok;
}
struct Total {
  int products = 0, beyond = 0, worse = 0, failed = 0;
  double worst = 0;
};
int main(int argc, char **argv) {
  if (argc < 2)
    return fprintf(stderr, "check_saved FILE...\n"), 2;
  runtime::Handle *h;
  OK(runtime::create(&h));
  cublasHandle_t nat, emu, g8;
  for (auto *q : {&nat, &emu, &g8})
    OK(cublasCreate(q));
  OK(cublasSetMathMode(nat, CUBLAS_DEFAULT_MATH));
  OK(cublasSetMathMode(emu, CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH));
  OK(cublasSetEmulationStrategy(emu, CUBLAS_EMULATION_STRATEGY_EAGER));
  void *blas;
  OK(cudaMalloc(&blas, size_t(32) << 20)); // as GEMMul8's README recommends
  OK(cublasSetWorkspace(g8, blas, size_t(32) << 20));
  const double one = 1, zero = 0;
  std::map<std::string, Total> totals;
  int unreadable = 0;
  printf("file,m,n,k,ta,tb,method,status,contract_ratio,max_ulp,max_e_elem,note\n");
  for (int a = 1; a < argc; ++a) {
    Saved s;
    if (!read(argv[a], &s)) {
      fprintf(stderr, "%s: not a saved product\n", argv[a]);
      ++unreadable;
      continue;
    }
    const int64_t m = s.m, n = s.n, k = s.k, lda = s.ta ? k : m, ldb = s.tb ? n : k;
    // Stored A is m x k, or k x m if op(A) = A^T; B likewise.
    const SampleTruth truth = sample_truth(s.A.data(), s.ta ? k : 1, s.ta ? 1 : m, s.B.data(),
                                           s.tb ? n : 1, s.tb ? 1 : k, m, n, k, 1024);
    std::vector<double> C(size_t(m * n));
    double *dA = nullptr, *dB = nullptr, *dC = nullptr;
    const bool room = !cudaMalloc(&dA, s.A.size() * 8) && !cudaMalloc(&dB, s.B.size() * 8) &&
                      !cudaMalloc(&dC, C.size() * 8);
    if (room) {
      OK(cudaMemcpy(dA, s.A.data(), s.A.size() * 8, cudaMemcpyHostToDevice));
      OK(cudaMemcpy(dB, s.B.data(), s.B.size() * 8, cudaMemcpyHostToDevice));
    }
    const std::string path = argv[a];
    const std::string file = path.substr(path.find_last_of('/') + 1);
    double native = 0; // contract ratio of cuBLAS native on this product
    // call returns 0 on success; note describes it afterwards.
    auto check = [&](const std::string &name, const std::function<int()> &call,
                     const std::function<std::string()> &note = [] { return std::string(); }) {
      Total &t = totals[name];
      ++t.products;
      int rc = room ? int(cudaMemset(dC, 0xff, C.size() * 8)) : int(cudaErrorMemoryAllocation);
      if (!rc)
        rc = call();
      if (!rc)
        rc = int(cudaDeviceSynchronize());
      if (!rc)
        rc = int(cudaMemcpy(C.data(), dC, C.size() * 8, cudaMemcpyDeviceToHost));
      cudaGetLastError(); // the next method starts clean
      double ratio = 0, ulp = 0, elem = 0;
      if (rc)
        ++t.failed;
      else {
        ratio = sample_contract(truth, C.data());
        sample_error(truth, C.data(), &ulp, &elem);
        t.beyond += ratio > 1;
        t.worst = std::max(t.worst, ratio);
        if (name == "cublas_native")
          native = ratio;
        t.worse += ratio > 1 && ratio > native;
      }
      printf("%s,%lld,%lld,%lld,%d,%d,%s,%s,%.17g,%.3g,%.3e,%s\n", file.c_str(), s.m, s.n, s.k, s.ta,
             s.tb, name.c_str(), rc ? ("failed rc=" + std::to_string(rc)).c_str() : "ok", ratio, ulp,
             elem, rc ? "" : note().c_str());
    };
    const auto ta = s.ta ? CUBLAS_OP_T : CUBLAS_OP_N, tb = s.tb ? CUBLAS_OP_T : CUBLAS_OP_N;
    for (cublasHandle_t q : {nat, emu})
      check(q == nat ? "cublas_native" : "cublas_emulated", [&] {
        return int(cublasDgemm_64(q, ta, tb, m, n, k, &one, dA, lda, dB, ldb, &zero, dC, m));
      });
    check("residuum",
          [&] {
            return runtime::dgemm(h, nullptr, {}, s.ta ? 'T' : 'N', s.tb ? 'T' : 'N', m, n, k, 1, dA,
                                  lda, dB, ldb, 0, dC, m);
          },
          [&] {
            dispatch::KernelPlan p{};
            runtime::plan_info(h, &p);
            return p.scheme == dispatch::Scheme::Native ? std::string("native")
                                                        : "s=" + std::to_string(p.basis_s);
          });
    for (int moduli = 14; moduli <= 20; ++moduli)
      check("gemmul8_int8_" + std::to_string(moduli), [&] {
        auto gemm = [&](void *w) {
          return gemmul8::gemm<gemmul8::Backend::INT8>(g8, ta, tb, size_t(m), size_t(n), size_t(k),
                                                       &one, dA, size_t(lda), dB, size_t(ldb), &zero,
                                                       dC, size_t(m), moduli, true, w);
        };
        void *work = nullptr;
        if (int rc = int(cudaMalloc(&work, size_t(gemm(nullptr)[0]))))
          return rc;
        gemm(work);
        const int rc = int(cudaPeekAtLastError()); // it reports nothing itself
        cudaDeviceSynchronize();
        cudaFree(work);
        return rc;
      });
    fflush(stdout);
    cudaFree(dA), cudaFree(dB), cudaFree(dC);
  }
  fprintf(stderr, "%-18s %9s %16s %18s %7s %12s\n", "method", "products", "beyond contract",
          "and beyond native", "failed", "worst ratio");
  for (auto &[name, t] : totals)
    fprintf(stderr, "%-18s %9d %16d %18d %7d %12.4g\n", name.c_str(), t.products, t.beyond, t.worse,
            t.failed, t.worst);
  OK(runtime::destroy(h));
  return unreadable ? 1 : 0;
}
