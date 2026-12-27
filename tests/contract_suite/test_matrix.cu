// Task 23: every contract x every generator x a grid of shapes, checked against the
// exact product. |T - AB| is computed in a fixed-point accumulator that holds every
// binary64 product exactly (validated against GMP by the CPU test exact_acc), and
// compared with the bound the contract promises plus half an ulp of T.
//   small shapes (<= 256^3): every entry; 4 transpose pairs x 4 (alpha, beta) pairs,
//     bit-identical to the epilogue of T, or to cuBLAS native if that path ran
//   large shapes: 1024 sampled entries, as op N, N and as (AB)^T = B^T A^T
//   complex: ZGEMM, every entry; three pairs of operations, 2M where it applies and 4M alone.
//     op(A) op(B) equals the real product A' B' (blas/complex/expand.h), which is checked.
// CSV on stdout: which path ran and how large the errors were. Exits at a violation.
// Arguments: "small" | "large" | "complex" [shape index].
#include "common/exact_acc.h"
#include "common/generators.h"
#include "gpu/dgemm_test_util.h"
#include "runtime/runtime.h"
#include <atomic>
#include <cublas_v2.h>
#include <mutex>
#include <thread>
using namespace residuum;
using residuum::test::ExactAcc;
using residuum::test::Family;
struct Gen {
  const char *name;
  Family f;
  double phi;
};
static const Gen kGens[] = {
    {"uniform", Family::Uniform, 1},       {"hpl", Family::Hpl, 1},
    {"phi=0.5", Family::Phi, .5},          {"phi=1", Family::Phi, 1},
    {"phi=2", Family::Phi, 2},             {"phi=3", Family::Phi, 3},
    {"phi=4", Family::Phi, 4},             {"cancel", Family::Cancel, 1},
    {"scaled", Family::Scaled, 1},         {"sparse", Family::Sparse, 1},
    {"normal", Family::Normal, 1},         {"rank1", Family::RankDef, 1},
    {"tie", Family::Tie, 1},               {"zero", Family::Zero, 1},
    {"minnormal", Family::MinNormal, 1},   {"subnormal", Family::Subnormal, 1},
    {"nearoverflow", Family::NearOverflow, 1}, {"rare", Family::Rare, 70},
    {"rare tiny", Family::Rare, 1000},     {"blocks", Family::Blocks, 60},
    {"band", Family::Band, 20}};
struct Named {
  const char *name;
  Contract c;
};
static const Named kContracts[] = {{"NativeCompat", {Accuracy::NativeCompat}},
                                   {"FastFp64", {Accuracy::FastFp64}},
                                   {"Bounded(rtol=1e-12)", {Accuracy::Bounded, 0, 1e-12}},
                                   {"Bounded(atol=1e-9)", {Accuracy::Bounded, 1e-9, 0}}};
struct Shape {
  int m, n, k;
};
static const Shape kSmall[] = {{1, 1, 2},       {33, 65, 64},    {129, 127, 130}, {256, 256, 16},
                               {256, 256, 32},  {200, 100, 256}, {128, 128, 128}, {256, 256, 256}};
static const Shape kLarge[] = {{4096, 4096, 16},  {4096, 4096, 32},   {4096, 4096, 64},
                               {4096, 4096, 128}, {4096, 4096, 256},  {4096, 4096, 512},
                               {1024, 1024, 1024}, {2048, 2048, 2048}, {4096, 4096, 4096},
                               {8192, 1024, 4096}, {1024, 8192, 4096}, {8192, 8192, 8192}};
static const Shape kComplex[] = {{1, 1, 2}, {33, 20, 26}, {64, 65, 130}, {128, 128, 128}};
static runtime::Handle *g_handle;
static cublasHandle_t g_native;
static std::mutex g_gpu, g_out;

struct Run { // result of one call, at the sampled entries
  int contract;
  bool swapped;
  DgemmDiag info;
  std::vector<uint64_t> t;
  const char *op = nullptr; // complex
};
static int call(const Contract &c, char ta, char tb, int m, int n, int k, double alpha,
                const DevBuf &A, int64_t lda, const DevBuf &B, int64_t ldb, double beta,
                const DevBuf &C, int64_t ldc) {
  const int rc = runtime::dgemm(g_handle, nullptr, c, ta, tb, m, n, k, alpha, A.ptr, lda, B.ptr,
                                ldb, beta, C.ptr, ldc);
  CUDA_OK(cudaDeviceSynchronize());
  return rc;
}
static void direct(char ta, char tb, int m, int n, int k, double alpha, const DevBuf &A,
                   int64_t lda, const DevBuf &B, int64_t ldb, double beta, const DevBuf &C,
                   int64_t ldc) {
  auto op = [](char t) { return t == 'N' ? CUBLAS_OP_N : CUBLAS_OP_T; };
  REQUIRE(!cublasDgemm(g_native, op(ta), op(tb), m, n, k, &alpha, A.ptr, int(lda), B.ptr,
                       int(ldb), &beta, C.ptr, int(ldc)));
  CUDA_OK(cudaDeviceSynchronize());
}
static bool emulated(const DgemmDiag &d) { return d.path == DgemmPath::Emulated; }

// All transposes and epilogues of one contract on a small problem.
static Run small_runs(int which, const Shape &sh, const test::Pair &p) {
  const auto [m, n, k] = sh;
  const Contract &c = kContracts[which].c;
  Run run{which, false, {}, {}};
  HostMat C0(m, n, m + 2, kCanary);
  std::mt19937_64 rng(uint64_t(m * 7 + n));
  std::uniform_real_distribution<double> u(-1, 1);
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < m; ++i)
      C0.set(i, j, u(rng));
  for (const char *op : {"NN", "TN", "NT", "TT"}) {
    const HostMat A = store(p.a, m, k, op[0] == 'T', 1), B = store(p.b, k, n, op[1] == 'T', 3);
    const DevBuf dA(A.bits, 1), dB(B.bits, 0);
    for (auto [alpha, beta] : {std::pair{1., 0.}, {-2.5, 0.}, {1., 1.}, {.3, -1.7}}) {
      const DevBuf dC(C0.bits, 1);
      REQUIRE(!call(c, op[0], op[1], m, n, k, alpha, dA, A.ld, dB, B.ld, beta, dC, C0.ld));
      const auto got = dC.read();
      const DgemmDiag &d = runtime::last_call(g_handle);
      if (run.t.empty()) {
        run.info = d;
        run.t.resize(size_t(m) * size_t(n));
        for (int j = 0; j < n; ++j)
          for (int i = 0; i < m; ++i)
            run.t[size_t(i + j * m)] = got[size_t(i + j * C0.ld)];
      }
      REQUIRE(d.path == run.info.path);
      std::vector<uint64_t> want = C0.bits;
      if (emulated(d)) {
        const Epilogue e = make_epilogue(alpha, beta);
        for (int j = 0; j < n; ++j)
          for (int i = 0; i < m; ++i) {
            uint64_t &x = want[size_t(i + j * C0.ld)];
            x = epilogue_apply_host(e, run.t[size_t(i + j * m)], x);
          }
      } else {
        const DevBuf dD(C0.bits, 1);
        direct(op[0], op[1], m, n, k, alpha, dA, A.ld, dB, B.ld, beta, dD, C0.ld);
        want = dD.read();
      }
      compare_c(got, want, emulated(d) ? "epilogue of T" : "cuBLAS native", m, n, k);
    }
  }
  return run;
}

struct Worst {
  double of_bound = 0, elem = 0, ulp = 0; // error / promised, / |A||B|, in ulp of AB
  int overflow = 0;
};
static double inf_norm(const double *x, int64_t count, int64_t step) {
  double r = 0;
  for (int64_t h = 0; h < count; ++h)
    r = std::max(r, std::fabs(x[h * step]));
  return r;
}
static __float128 one_norm(const double *x, int64_t count, int64_t step) {
  __float128 r = 0;
  for (int64_t h = 0; h < count; ++h)
    r += std::fabs(x[h * step]);
  return r;
}
// Checks every run at sample q against the exact sums.
static void check(const Gen &g, const Shape &sh, const test::Pair &p,
                  const std::vector<std::pair<int, int>> &at, const std::vector<Run> &runs) {
  const auto [m, n, k] = sh;
  std::vector<Worst> worst(runs.size());
  ExactAcc pos, neg;
  for (size_t q = 0; q < at.size(); ++q) {
    const auto [i, j] = at[q];
    const double *a = p.a.data() + i, *b = p.b.data() + size_t(j) * size_t(k);
    pos.clear(), neg.clear();
    for (int h = 0; h < k; ++h) {
      const double x = a[size_t(h) * size_t(m)], y = b[h];
      ((std::signbit(x) != std::signbit(y)) ? neg : pos).add(x, y);
    }
    const __float128 sum = pos.value() + neg.value();
    const __float128 exact = ExactAcc::error(pos, neg, 0.); // |0 - AB|
    for (size_t r = 0; r < runs.size(); ++r) {
      const Contract &c = kContracts[runs[r].contract].c;
      const double t = std::bit_cast<double>(runs[r].t[q]);
      __float128 promise;
      if (!emulated(runs[r].info)) // gamma_K, and one underflow per operation
        promise = sum * (k * 0x1p-53 / (1 - k * 0x1p-53)) + __float128(k) * 0x1p-1074;
      else if (c.accuracy == Accuracy::NativeCompat)
        promise = sum * 0x1p-53;
      else if (c.accuracy == Accuracy::FastFp64)
        promise = __float128(1e-14) * inf_norm(a, k, m) * inf_norm(b, k, 1);
      else
        promise = c.atol + __float128(c.rtol) * one_norm(a, k, m) * inf_norm(b, k, 1);
      if (!std::isfinite(t)) { // only right if the sum may round beyond the range
        const __float128 top = __float128(0x1.fffffffffffffp1023) + __float128(0x1p970);
        REQUIRE(sum + promise >= top && (!emulated(runs[r].info) || exact + promise >= top));
        ++worst[r].overflow;
        continue;
      }
      const double mag = std::fabs(t);
      const __float128 half = __float128(std::nextafter(mag, INFINITY) - mag) / 2;
      const __float128 half_ulp = mag == 0x1.fffffffffffffp1023 ? __float128(0x1p970) : half;
      const __float128 error = ExactAcc::error(pos, neg, t);
      // The two conversions to 113 bits lose less than 2^-100 of each side.
      if (error > (promise + half_ulp) * (1 + __float128(0x1p-100))) {
        fprintf(stderr, "VIOLATED %s %s (%d,%d,%d) at (%d,%d): error %g, promised %g + %g\n",
                g.name, kContracts[runs[r].contract].name, m, n, k, i, j, double(error),
                double(promise), double(half_ulp));
        exit(1);
      }
      Worst &w = worst[r];
      if (promise + half_ulp > 0)
        w.of_bound = std::max(w.of_bound, double(error / (promise + half_ulp)));
      if (sum > 0)
        w.elem = std::max(w.elem, double(error / sum));
      if (exact > 0) {
        const double ref = double(exact);
        if (std::isfinite(ref) && ref < 0x1p1023)
          w.ulp = std::max(w.ulp, double(error / (std::nextafter(ref, INFINITY) - ref)));
      }
    }
  }
  std::lock_guard lock(g_out);
  for (size_t r = 0; r < runs.size(); ++r) {
    const auto &kp = runs[r].info.kernel_plan;
    printf("%s,%d,%d,%d,%s,%s,%s,%d,%d,%lld,%d,%.3g,%.3g,%.3g,%d,%lld\n", g.name, m, n, k,
           kContracts[runs[r].contract].name, runs[r].op ? runs[r].op : runs[r].swapped ? "TT" : "NN",
           emulated(runs[r].info) ? "emulated" : "native", emulated(runs[r].info) ? kp.basis_s : 0,
           kp.outliers, (long long)kp.repaired, int(kp.fallback_reason), worst[r].of_bound, worst[r].elem, worst[r].ulp,
           worst[r].overflow, (long long)kp.scaled_k);
  }
  fflush(stdout);
}

// Real and imaginary parts are two pairs of the same kind.
static void complex_problem(const Gen &g, const Shape &sh, uint64_t seed) {
  const auto [m, n, k] = sh;
  const test::Pair re = test::generate(g.f, m, k, n, seed, g.phi),
                   im = test::generate(g.f, m, k, n, seed + 100000, g.phi);
  test::Pair real; // A' (2m x 2k) and B' (2k x n)
  real.a.resize(size_t(4 * m) * size_t(k)), real.b.resize(size_t(2 * k) * size_t(n));
  for (int h = 0; h < k; ++h)
    for (int i = 0; i < m; ++i) {
      const size_t at = size_t(i) + size_t(h) * size_t(m);
      double *left = &real.a[size_t(2 * i) + size_t(2 * h) * size_t(2 * m)], *right = left + 2 * m;
      left[0] = right[1] = re.a[at], left[1] = im.a[at], right[0] = -im.a[at];
    }
  for (size_t e = 0; e < re.b.size(); ++e)
    real.b[2 * e] = re.b[e], real.b[2 * e + 1] = im.b[e];
  // op(X) = rows x cols as stored, interleaved, with canaries behind every column.
  const auto stored = [&](const std::vector<double> &x, const std::vector<double> &y, int rows, int cols,
                          char op, int pad) {
    const int r = op == 'N' ? rows : cols, c = op == 'N' ? cols : rows;
    std::vector<uint64_t> z(size_t(2 * (r + pad)) * size_t(c), kCanary);
    for (int j = 0; j < cols; ++j)
      for (int i = 0; i < rows; ++i) {
        const size_t from = size_t(i) + size_t(j) * size_t(rows),
                     to = 2 * (op == 'N' ? size_t(i) + size_t(j) * size_t(r + pad)
                                         : size_t(j) + size_t(i) * size_t(r + pad));
        z[to] = std::bit_cast<uint64_t>(x[from]);
        z[to + 1] = std::bit_cast<uint64_t>(op == 'C' ? -y[from] : y[from]);
      }
    return z;
  };
  std::vector<std::pair<int, int>> at;
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < 2 * m; ++i)
      at.push_back({i, j});
  std::vector<Run> runs;
  {
    std::lock_guard lock(g_gpu);
    static const char *const names[3][2] = {{"NN", "NN 4M"}, {"CT", "CT 4M"}, {"TC", "TC 4M"}};
    for (int o = 0; o < 3; ++o) {
      const char ta = names[o][0][0], tb = names[o][0][1];
      const DevBuf A(stored(re.a, im.a, m, k, ta, 1), 0), B(stored(re.b, im.b, k, n, tb, 2), 0);
      const int lda = (ta == 'N' ? m : k) + 1, ldb = (tb == 'N' ? k : n) + 2;
      for (int c = 0; c < 4; ++c)
        for (bool four : {false, true}) {
          const DevBuf C(std::vector<uint64_t>(at.size(), kCanary), 0);
          REQUIRE(!runtime::zgemm(g_handle, nullptr, kContracts[c].c,
                                  {ta, tb, m, n, k, {1, 0}, A.ptr, lda, B.ptr, ldb, {0, 0}, C.ptr, m, four}));
          CUDA_OK(cudaDeviceSynchronize());
          const DgemmDiag d = runtime::last_call(g_handle);
          REQUIRE(!four || !d.kernel_plan.gaussian);
          runs.push_back({c, false, d, C.read(), names[o][!d.kernel_plan.gaussian]});
        }
    }
  }
  check(g, {2 * m, n, 2 * k}, real, at, runs);
}

static void problem(const Gen &g, const Shape &sh, bool small, uint64_t seed) {
  const auto [m, n, k] = sh;
  const test::Pair p = test::generate(g.f, m, k, n, seed, g.phi);
  std::vector<std::pair<int, int>> at;
  std::vector<Run> runs;
  if (small) {
    for (int j = 0; j < n; ++j)
      for (int i = 0; i < m; ++i)
        at.push_back({i, j});
    std::lock_guard lock(g_gpu);
    for (int c = 0; c < 4; ++c)
      runs.push_back(small_runs(c, sh, p));
  } else {
    std::mt19937_64 rng(seed + 1);
    for (int q = 0; q < 1024; ++q)
      at.push_back({int(rng() % uint64_t(m)), int(rng() % uint64_t(n))});
    std::lock_guard lock(g_gpu);
    static std::vector<uint64_t> host; // guarded by g_gpu
    host.resize(size_t(m) * size_t(n));
    auto bits = [](const std::vector<double> &x) {
      const auto *b = reinterpret_cast<const uint64_t *>(x.data());
      return std::vector<uint64_t>(b, b + x.size());
    };
    const DevBuf A(bits(p.a), 0), B(bits(p.b), 0), C(host, 0);
    for (int c = 0; c < 4; ++c)
      for (bool swapped : {false, true}) {
        const Contract &want = kContracts[c].c;
        REQUIRE(!(swapped ? call(want, 'T', 'T', n, m, k, 1, B, k, A, m, 0, C, n)
                          : call(want, 'N', 'N', m, n, k, 1, A, m, B, k, 0, C, m)));
        Run run{c, swapped, runtime::last_call(g_handle), {}};
        CUDA_OK(cudaMemcpy(host.data(), C.ptr, host.size() * 8, cudaMemcpyDeviceToHost));
        for (auto [i, j] : at)
          run.t.push_back(host[swapped ? size_t(j) + size_t(i) * size_t(n)
                                       : size_t(i) + size_t(j) * size_t(m)]);
        runs.push_back(std::move(run));
      }
  }
  // Bounded normalizes by |A_i|_1 |B_j|_inf: the swapped call promises it for B^T A^T.
  if (!small)
    std::erase_if(runs, [](const Run &r) {
      return r.swapped && kContracts[r.contract].c.accuracy == Accuracy::Bounded &&
             kContracts[r.contract].c.rtol != 0;
    });
  check(g, sh, p, at, runs);
}

int main(int argc, char **argv) {
  const bool complex = argc > 1 && !std::strcmp(argv[1], "complex");
  const bool small = argc < 2 || !std::strcmp(argv[1], "small");
  const int only = argc > 2 ? atoi(argv[2]) : -1;
  REQUIRE(!runtime::create(&g_handle) && !cublasCreate(&g_native));
  REQUIRE(!cublasSetMathMode(g_native, CUBLAS_DEFAULT_MATH));
  printf("data,m,n,k,contract,op,path,s,outliers,repaired,reason,error_of_promise,error_of_S,ulp,overflow,scaled_k\n");
  std::vector<std::pair<const Gen *, const Shape *>> work;
  int index = 0;
  auto add = [&](const Shape &sh) {
    if (only < 0 || only == index)
      for (auto &g : kGens)
        work.push_back({&g, &sh});
    ++index;
  };
  if (complex)
    for (auto &sh : kComplex)
      add(sh);
  else if (small)
    for (auto &sh : kSmall)
      add(sh);
  else
    for (auto &sh : kLarge)
      add(sh);
  std::atomic<size_t> next = 0;
  std::vector<std::thread> pool;
  for (int t = 0; t < 8; ++t)
    pool.emplace_back([&] {
      for (size_t w; (w = next++) < work.size();)
        if (complex)
          complex_problem(*work[w].first, *work[w].second, 2300 + w);
        else
          problem(*work[w].first, *work[w].second, small, 2300 + w);
    });
  for (auto &t : pool)
    t.join();
  REQUIRE(!runtime::destroy(g_handle));
  fprintf(stderr, "PASS contracts hold on %zu problems (%s)\n", work.size(),
          complex ? "complex, every entry" : small ? "every entry" : "1024 samples each");
}
