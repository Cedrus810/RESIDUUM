// Square products by the rules of docs/bench_protocol.md: ours, cuBLAS native and FP64
// emulation, and GEMMul8 with every setting worth comparing.
//   bench_protocol OUT.csv N PROCESS [heat seconds | -] [distribution index | -1] [z]
// z: complex products (ZGEMM, 8 n^3 operations) into a file of their own.
// PROCESS (0, 1, 2) rotates the order of the methods. One line per method is appended to
// OUT.csv (1024 samples as ever, and 16384: wide_*) when it is done; lines already there are skipped, so the same command resumes.
// PROTOCOL_METHODS="name[:moduli:fast] ..." keeps only these methods.
// The last column tells d from z, so that a file holding both by mistake skips nothing. A line that
// was cut off when the program was killed is removed and measured again.
// Failures become lines too (status). tools/report/bench_table.py makes the tables.
#include "../common/matrices.h"
#include "../common/protocol.h"
#include "../common/sample_error.h"
#include "runtime/runtime.h"
#include <algorithm>
#include <cstring>
#include <cublasLt.h>
#include <filesystem>
#include <fstream>
#include <gemmul8.hpp>
#include <memory>
#include <set>
#include <sstream>
using namespace residuum;
#define OK(x)                                                                  \
  do {                                                                         \
    if (int rc_ = int(x)) {                                                    \
      fprintf(stderr, "%s:%d rc=%d: %s\n", __FILE__, __LINE__, rc_, #x);       \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)
// Everything a method owns lives as long as one measurement: no method runs with less
// memory because of another one.
struct Method {
  virtual ~Method() = default;
  virtual int call() = 0;              // enqueues C = A B, 0 = success
  virtual size_t workspace() { return 0; } // bytes, after the first call
  virtual std::string note() { return ""; } // untimed, after the last call
};
struct Problem {
  size_t n;
  const double *A, *B;
  double *C;
  bool z; // interleaved complex matrices
};
static const double kOne = 1, kZero = 0;
static const cuDoubleComplex kOneZ{1, 0}, kZeroZ{0, 0};
static const cuDoubleComplex *z(const double *x) { return reinterpret_cast<const cuDoubleComplex *>(x); }
static cuDoubleComplex *z(double *x) { return reinterpret_cast<cuDoubleComplex *>(x); }
static size_t free_bytes() {
  size_t free = 0, total;
  cudaDeviceSynchronize();
  cudaMemGetInfo(&free, &total);
  return free;
}
struct Cublas : Method {
  Problem p;
  cublasHandle_t h = nullptr;
  size_t before;
  bool ok;
  Cublas(const Problem &p, bool emulate) : p(p), before(free_bytes()) {
    ok = !cublasCreate(&h);
    if (emulate)
      ok = ok && !cublasSetMathMode(h, CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH) &&
           !cublasSetEmulationStrategy(h, CUBLAS_EMULATION_STRATEGY_EAGER);
    else
      ok = ok && !cublasSetMathMode(h, CUBLAS_DEFAULT_MATH);
  }
  ~Cublas() override {
    if (h)
      cublasDestroy(h);
  }
  int call() override {
    const int n = int(p.n);
    return !ok ? -1
           : p.z ? int(cublasZgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &kOneZ, z(p.A), n, z(p.B), n,
                                   &kZeroZ, z(p.C), n))
               : int(cublasDgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &kOne, p.A, n, p.B, n,
                                 &kZero, p.C, n));
  }
  // What the handle still holds after a call: a lower bound of its peak.
  size_t workspace() override {
    const size_t now = free_bytes();
    return before > now ? before - now : 0;
  }
  std::string note() override {
    return "bits=" + protocol::bits_text(protocol::mantissa_bits(h, [&] { return call(); }));
  }
};
struct Ours : Method {
  Problem p;
  runtime::Handle *h = nullptr;
  bool four; // ZGEMM by the 4M method only, for comparison
  Contract contract;
  int rc;
  explicit Ours(const Problem &p, bool four = false, Contract c = {Accuracy::NativeLevel})
      : p(p), four(four), contract(c), rc(runtime::create(&h)) {}
  ~Ours() override {
    if (h)
      runtime::destroy(h);
  }
  int call() override {
    const int64_t n = int64_t(p.n);
    if (!rc && p.z)
      return runtime::zgemm(h, nullptr, contract, {'N', 'N', n, n, n, {1, 0}, p.A, n, p.B, n, {0, 0}, p.C, n, four});
    return rc ? rc : runtime::dgemm(h, nullptr, contract, 'N', 'N', n, n, n, 1, p.A, n, p.B, n, 0, p.C, n);
  }
  dispatch::KernelPlan plan() {
    dispatch::KernelPlan k{};
    runtime::plan_info(h, &k);
    return k;
  }
  size_t workspace() override { return size_t(plan().workspace_bytes); }
  std::string note() override {
    const auto k = plan();
    if (k.scheme == dispatch::Scheme::Native)
      return "native reason=" + std::to_string(int(k.fallback_reason));
    return (p.z ? k.gaussian ? "2M " : "4M " : "") + ("s=" + std::to_string(k.basis_s)) + " q=" + std::to_string(k.qa) + "+" + std::to_string(k.qb) + " windows=" + std::to_string(k.windows) + " strassen=" + std::to_string(k.strassen) +
           " outliers=" + std::to_string(k.outliers) + " repaired=" + std::to_string(k.repaired) +
           " block=" + std::to_string(k.block_m) + "x" + std::to_string(k.block_n) + "x" +
           std::to_string(k.block_k) + (p.z ? stages() : "");
  }
  std::string stages() { // of the last call
    runtime::Diagnostics g;
    if (runtime::diagnostics(h, &g))
      return "";
    using runtime::Stage;
    char t[120];
    snprintf(t, sizeof t, " scan=%.3f bound=%.3f encode=%.3f modgemm=%.3f crt=%.3f", g.ms[int(Stage::Scan)],
             g.ms[int(Stage::Product)], g.ms[int(Stage::Encode)], g.ms[int(Stage::Modgemm)],
             g.ms[int(Stage::Crt)]);
    return t;
  }
};
struct Gemmul8 : Method {
  static constexpr size_t kBlasWork = size_t(32) << 20; // as its README recommends
  Problem p;
  bool int8, fast;
  int moduli;
  cublasHandle_t h = nullptr;
  cublasLtHandle_t lt = nullptr;
  void *blas = nullptr, *work = nullptr;
  size_t need = 0;
  bool ok;
  Gemmul8(const Problem &p, bool int8, int moduli, bool fast)
      : p(p), int8(int8), fast(fast), moduli(moduli) {
    ok = int8 ? !cublasCreate(&h) && !cudaMalloc(&blas, kBlasWork) &&
                    !cublasSetWorkspace(h, blas, kBlasWork)
              : !cublasLtCreate(&lt);
    if (ok) {
      need = size_t(gemm(nullptr)[0]);
      ok = !cudaMalloc(&work, need);
    }
  }
  ~Gemmul8() override {
    cudaDeviceSynchronize();
    if (h)
      cublasDestroy(h);
    if (lt)
      cublasLtDestroy(lt);
    cudaFree(work), cudaFree(blas);
  }
  std::vector<double> gemm(void *w) {
    constexpr auto N = CUBLAS_OP_N;
    const size_t n = p.n;
    using gemmul8::Backend;
    if (p.z)
      return int8 ? gemmul8::gemm<Backend::INT8>(h, N, N, n, n, n, &kOneZ, z(p.A), n, z(p.B), n, &kZeroZ,
                                                 z(p.C), n, moduli, fast, w)
                  : gemmul8::gemmLt<Backend::FP8>(lt, N, N, n, n, n, &kOneZ, z(p.A), n, z(p.B), n, &kZeroZ,
                                                  z(p.C), n, moduli, fast, w);
    return int8 ? gemmul8::gemm<gemmul8::Backend::INT8>(h, N, N, n, n, n, &kOne, p.A, n, p.B, n,
                                                        &kZero, p.C, n, moduli, fast, w)
                : gemmul8::gemmLt<gemmul8::Backend::FP8>(lt, N, N, n, n, n, &kOne, p.A, n, p.B, n,
                                                         &kZero, p.C, n, moduli, fast, w);
  }
  int call() override {
    if (!ok)
      return -1;
    gemm(work);
    return int(cudaPeekAtLastError()); // it reports nothing itself
  }
  size_t workspace() override { return need + (int8 ? kBlasWork : 0); }
};
struct Entry {
  std::string name;
  int moduli, fast;
  int reps;
  std::function<std::unique_ptr<Method>(const Problem &)> make;
};
static std::vector<Entry> entries(size_t n, bool complex) {
  std::vector<Entry> e;
  e.push_back({"residuum", 0, 0, 20, [](const Problem &p) { return std::make_unique<Ours>(p); }});
  if (!complex) {
    e.push_back({"residuum_fixed", 15, 0, 20, [](const Problem &p) {
                   Contract c{Accuracy::FixedModuli};
                   c.moduli = 15;
                   return std::make_unique<Ours>(p, false, c);
                 }});
    e.push_back({"residuum_proved", 0, 0, 20, [](const Problem &p) {
                   return std::make_unique<Ours>(p, false, Contract{Accuracy::NativeCompat});
                 }});
  }
  if (complex)
    e.push_back({"residuum_4m", 0, 0, 20, [](const Problem &p) { return std::make_unique<Ours>(p, true); }});
  e.push_back({"cublas_emulated", 0, 0, 20,
               [](const Problem &p) { return std::make_unique<Cublas>(p, true); }});
  e.push_back({"cublas_native", 0, 0, n >= 8192 ? 3 : 10,
               [](const Problem &p) { return std::make_unique<Cublas>(p, false); }});
  for (bool int8 : {true, false})
    for (int moduli = int8 ? 14 : 10; moduli <= (int8 ? 20 : 15); ++moduli)
      for (bool fast : {true, false})
        e.push_back({int8 ? "gemmul8_int8" : "gemmul8_fp8", moduli, fast, 20,
                     [=](const Problem &p) { return std::make_unique<Gemmul8>(p, int8, moduli, fast); }});
  if (const char *only = getenv("PROTOCOL_METHODS")) {
    std::set<std::string> keep;
    std::istringstream in(only);
    for (std::string x; in >> x;)
      keep.insert(x);
    std::erase_if(e, [&](const Entry &x) {
      return !keep.count(x.name) &&
             !keep.count(x.name + ":" + std::to_string(x.moduli) + ":" + std::to_string(x.fast));
    });
  }
  return e;
}
constexpr int kWide = 16384;
// Real and imaginary parts are elements of the real 2n x n matrix C = [Re -Im; Im Re] B, rows
// interleaved as they are stored.
static SampleTruth complex_truth(const std::vector<double> &A, const std::vector<double> &B, int64_t n) {
  std::vector<double> X(size_t(4 * n * n));
  for (int64_t k = 0; k < n; ++k)
    for (int64_t i = 0; i < n; ++i) {
      const double re = A[size_t(2 * (i + k * n))], im = A[size_t(2 * (i + k * n) + 1)];
      double *left = &X[size_t(2 * i + 2 * k * 2 * n)], *right = left + 2 * n;
      left[0] = re, left[1] = im, right[0] = -im, right[1] = re;
    }
  return sample_truth(X.data(), 1, 2 * n, B.data(), 1, 2 * n, 2 * n, n, 2 * n, kWide);
}
int main(int argc, char **argv) {
  if (argc < 4)
    return fprintf(stderr, "bench_protocol OUT.csv N PROCESS [heat seconds | -] [distribution] [z]\n"), 2;
  const std::string path = argv[1];
  const bool complex = argc > 6 && !strcmp(argv[6], "z");
  const size_t n = size_t(atoll(argv[2])), numbers = n * n * (complex ? 2 : 1), bytes = numbers * 8;
  const int process = atoi(argv[3]);
  const double seconds = argc > 4 && strcmp(argv[4], "-") ? atof(argv[4]) : n >= 4096 ? 90 : 0;
  const int only = argc > 5 ? atoi(argv[5]) : -1;
  const auto key = [&](int d, const Entry &e) {
    return std::to_string(process) + "," + kDist[d] + "," + std::to_string(n) + "," + e.name + "," +
           std::to_string(e.moduli) + "," + std::to_string(e.fast) + ",";
  };
  const std::string type = complex ? "z" : "d";
  std::vector<std::string> lines;
  {
    std::ifstream in(path);
    size_t whole = 0;
    bool cut = false;
    for (std::string l; std::getline(in, l);)
      if (in.eof()) // no newline
        cut = true;
      else
        whole += l.size() + 1, lines.push_back(l);
    in.close();
    if (cut)
      std::filesystem::resize_file(path, whole);
  }
  constexpr int kType = 15; // commas before the type; files from before 2026-12-29 have no such column
  const auto done = [&](const std::string &k) {
    return std::any_of(lines.begin(), lines.end(), [&](const std::string &l) {
      return l.compare(0, k.size(), k) == 0 && (std::count(l.begin(), l.end(), ',') < kType ||
                                                l.substr(l.rfind(',') + 1) == type);
    });
  };
  FILE *out = fopen(path.c_str(), "a");
  if (!out)
    return fprintf(stderr, "cannot write %s\n", path.c_str()), 1;
  if (lines.empty())
    fprintf(out, "process,dist,n,method,moduli,fast,status,contract_ratio,max_ulp,max_e_elem,"
                 "workspace_bytes,note,wide_e_elem,wide_e_rms,ms,type\n"), fflush(out);
  const std::vector<Entry> all = entries(n, complex);
  // Data and reference values first: the GPU must not cool down while the host computes.
  struct Data {
    int dist;
    std::vector<double> A, B;
    std::unique_ptr<SampleTruth> truth; // assigning one does not compile before SM90
  };
  std::vector<Data> data;
  for (int d = 0; d < 4; ++d) {
    if ((only >= 0 && d != only) ||
        std::all_of(all.begin(), all.end(), [&](const Entry &e) { return done(key(d, e)); }))
      continue;
    Data x;
    x.dist = d, x.A.resize(numbers), x.B.resize(numbers);
    if (complex) {
      // Real and imaginary parts are independent real matrices of the usual kind.
      std::vector<double> part(n * n);
      for (int p = 0; p < 4; ++p) {
        fill(part, int64_t(n), d, 4 * d + p + 1);
        std::vector<double> &to = p < 2 ? x.A : x.B;
        for (size_t e = 0; e < n * n; ++e)
          to[2 * e + size_t(p % 2)] = part[e];
      }
      x.truth = std::make_unique<SampleTruth>(complex_truth(x.A, x.B, int64_t(n)));
    } else {
      fill(x.A, int64_t(n), d, 2 * d + 1); // the seeds of bench_gemmul8 and bench_contract
      fill(x.B, int64_t(n), d, 2 * d + 2);
      x.truth = std::make_unique<SampleTruth>(
          sample_truth(x.A.data(), x.B.data(), int64_t(n), kWide));
    }
    data.push_back(std::move(x));
  }
  if (data.empty())
    return fprintf(stderr, "nothing left to do\n"), 0;
  {
    cublasHandle_t h;
    OK(cublasCreate(&h));
    fprintf(stderr, "cuBLAS %s, heating %.0f s\n", protocol::cublas_version(h).c_str(), seconds);
    cublasDestroy(h);
  }
  const protocol::Heater heater(seconds);
  if (!protocol::heat(heater))
    return fprintf(stderr, "heating failed\n"), 1;
  double *A, *B, *C;
  for (auto *x : {&A, &B, &C})
    OK(cudaMalloc(x, bytes));
  std::vector<double> hC(numbers);
  cudaEvent_t e0, e1;
  OK(cudaEventCreate(&e0));
  OK(cudaEventCreate(&e1));
  for (const Data &x : data) {
    OK(cudaMemcpy(A, x.A.data(), bytes, cudaMemcpyHostToDevice));
    OK(cudaMemcpy(B, x.B.data(), bytes, cudaMemcpyHostToDevice));
    for (size_t i = 0; i < all.size(); ++i) {
      const Entry &e = all[(i + size_t(process) * all.size() / 3) % all.size()];
      if (done(key(x.dist, e)))
        continue;
      // A method that silently writes nothing must not inherit the last result.
      OK(cudaMemset(C, 0xff, bytes));
      std::unique_ptr<Method> m = e.make({n, A, B, C, complex});
      int rc = 0;
      const std::vector<float> ms = protocol::on_warm_gpu(heater, [&] {
        std::vector<float> v;
        for (int r = -2; r < e.reps && !rc; ++r) { // two warm-up calls
          float t = 0;
          OK(cudaEventRecord(e0));
          rc = m->call();
          OK(cudaEventRecord(e1));
          if (!rc)
            rc = int(cudaEventSynchronize(e1));
          if (!rc)
            rc = int(cudaEventElapsedTime(&t, e0, e1));
          if (r >= 0 && !rc)
            v.push_back(t);
        }
        return v;
      });
      std::string status = "ok", note;
      double ulp = 0, elem = 0, ratio = 0, wide = 0, rms = 0;
      size_t work = 0;
      if (rc)
        status = "failed rc=" + std::to_string(rc);
      else {
        OK(cudaMemcpy(hC.data(), C, bytes, cudaMemcpyDeviceToHost));
        const SampleTruth few = first_samples(*x.truth, 1024);
        sample_error(few, hC.data(), &ulp, &elem);
        ratio = sample_contract(few, hC.data());
        double unused;
        sample_error(*x.truth, hC.data(), &unused, &wide);
        rms = sample_rms(*x.truth, hC.data());
        work = m->workspace();
        note = m->note();
      }
      m.reset();
      cudaGetLastError(); // the next method starts clean
      fprintf(out, "%s%s,%.17g,%.3g,%.3e,%zu,%s,%.3e,%.3e,", key(x.dist, e).c_str(), status.c_str(), ratio,
              ulp, elem, work, note.c_str(), wide, rms);
      for (size_t r = 0; r < ms.size(); ++r)
        fprintf(out, "%s%.4f", r ? " " : "", ms[r]);
      fprintf(out, ",%s\n", type.c_str());
      fflush(out);
    }
  }
  fclose(out);
}
