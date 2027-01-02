// The FP32 interface (src/blas/sgemm): which way a call goes, that C is that of the fused kernel or
// of native SGEMM bit by bit, prepared weights, streams, graph capture, limits and bad arguments.
// On other GPUs than SM120 every product is native; what does not depend on the way is tested all
// the same.
#include "blas/sgemm/sgemm.h"
#include "kernels/sm120/fp32/gemm_6x8.cuh"
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cublas_v2.h>
#include <memory>
#include <random>
#include <vector>
using namespace residuum;
using fp32::Path;
using fp32::Reason;
using fp32::Status;
#define REQUIRE(x) do { if (!(x)) fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x), exit(1); } while (0)
#define OK(x) REQUIRE((x) == Status::Ok)
using Floats = std::vector<float>;
static bool ours; // this GPU has the fused kernel
constexpr uint32_t kCanary = 0xa5a5a5a5u;
struct Dev {
  size_t n;
  float *p = nullptr;
  explicit Dev(size_t n) : n(n) { REQUIRE(!cudaMalloc(&p, n * 4 + 4) && !cudaMemset(p, 0xa5, n * 4)); }
  explicit Dev(const Floats &x) : Dev(x.size()) { put(x); }
  Dev(const Dev &) = delete;
  ~Dev() { cudaFree(p); }
  void put(const Floats &x) const { REQUIRE(!cudaMemcpy(p, x.data(), x.size() * 4, cudaMemcpyHostToDevice)); }
  std::vector<uint32_t> read() const {
    std::vector<uint32_t> x(n);
    REQUIRE(!cudaDeviceSynchronize() && !cudaMemcpy(x.data(), p, n * 4, cudaMemcpyDeviceToHost));
    return x;
  }
};
static Floats random(size_t rows, size_t cols, size_t ld, unsigned seed, float phi = 0) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> g;
  Floats x(rows * ld, NAN); // the padding must not be read
  for (size_t i = 0; i < rows; ++i)
    for (size_t j = 0; j < cols; ++j)
      x[i * ld + j] = g(rng) * (phi ? std::exp(phi * g(rng)) : 1);
  return x;
}
struct Problem {
  char op;
  int64_t m, n, k, lda, ldb, ldc;
  Floats A, B;
  Problem(char op, int64_t m, int64_t n, int64_t k, unsigned seed, int pad = 0, float phi_a = 0, float phi_b = 0)
      : op(op), m(m), n(n), k(k), lda(k + pad), ldb((op == 'T' ? k : n) + 2 * pad), ldc(n + 3 * pad),
        A(random(size_t(m), size_t(k), size_t(lda), seed, phi_a)),
        B(random(size_t(rows()), size_t(cols()), size_t(ldb), seed + 1, phi_b)) {}
  int64_t rows() const { return op == 'T' ? n : k; }
  int64_t cols() const { return op == 'T' ? k : n; }
  size_t size() const { return size_t(m * ldc); }
};
static std::vector<uint32_t> native(const Problem &p, const Dev &A, const Dev &B) {
  static cublasHandle_t h = [] {
    cublasHandle_t x;
    REQUIRE(!cublasCreate(&x) && !cublasSetMathMode(x, CUBLAS_DEFAULT_MATH));
    return x;
  }();
  const Dev C(p.size());
  const float one = 1, zero = 0;
  REQUIRE(!cublasSgemm(h, p.op == 'T' ? CUBLAS_OP_T : CUBLAS_OP_N, CUBLAS_OP_N, int(p.n), int(p.m), int(p.k), &one, B.p,
                       int(p.ldb), A.p, int(p.lda), &zero, C.p, int(p.ldc)));
  return C.read();
}
static std::vector<uint32_t> fused(const Problem &p, const Dev &A, const Dev &B) {
  using namespace sm120::fp32;
  const int64_t pitch = pitch_of(p.k), ints = (pitch + 3) / 4;
  const Dev pa(size_t(3 * p.m * ints)), pb(size_t(3 * p.n * ints)), ea(size_t(p.m)), eb(size_t(p.n)), rest(size_t(p.m + p.n + 9) * 4),
      sum(sum_bytes(int(p.m), int(p.n), int(p.k)) / 4 + 2), C(p.size());
  const Sliced a{reinterpret_cast<int8_t *>(pa.p), reinterpret_cast<int32_t *>(ea.p), int(p.m), int(p.k), pitch},
      b{reinterpret_cast<int8_t *>(pb.p), reinterpret_cast<int32_t *>(eb.p), int(p.n), int(p.k), pitch};
  auto *spread = reinterpret_cast<Spread *>(rest.p);
  auto *scratch = reinterpret_cast<Vector *>(rest.p + 16);
  REQUIRE(!pack(0, true, A.p, p.lda, a, spread, scratch) && !pack(0, p.op == 'T', B.p, p.ldb, b, spread, scratch) &&
          !gemm(0, a, b, C.p, p.ldc, reinterpret_cast<int64_t *>(sum.p)));
  return C.read();
}
// want: how it goes on SM120.
static void went(const fp32::Handle *h, Path path, Reason why) {
  const fp32::Info i = last_call(h);
  if (!ours && path != Path::Empty)
    path = Path::Native, why = Reason::Arch;
  if (i.path != path || i.reason != why)
    fprintf(stderr, "path %d reason %d, want %d %d\n", int(i.path), int(i.reason), int(path), int(why)), exit(1);
  REQUIRE((i.workspace_bytes > 0) == (path == Path::Fused));
}
static void check(fp32::Handle *h, const Problem &p, Path path, Reason why, bool prepared) {
  const Dev A(p.A), B(p.B), C(p.size());
  if (prepared) {
    fp32::Prepared *w;
    const char op[2] = {p.op, 0};
    OK(prepare(h, 0, op, p.rows(), p.cols(), B.p, p.ldb, &w));
    OK(run_prepared(h, 0, p.op, p.m, A.p, p.lda, w, C.p, p.ldc));
    went(h, path, why);
    OK(destroy(w));
  } else {
    OK(run(h, 0, p.op, p.m, p.n, p.k, A.p, p.lda, B.p, p.ldb, C.p, p.ldc));
    went(h, path, why);
  }
  REQUIRE(C.read() == (ours && path == Path::Fused ? fused(p, A, B) : native(p, A, B)));
}
static void test_paths(fp32::Handle *h) {
  int count = 0;
  for (char op : {'T', 'N'})
    for (bool prepared : {false, true}) {
      unsigned seed = 10u * unsigned(++count);
      check(h, {op, 2048, 1024, 512, seed}, Path::Fused, Reason::None, prepared);
      check(h, {op, 2050, 1031, 517, seed + 1, 3}, Path::Fused, Reason::None, prepared); // tails, padded
      check(h, {op, 1024, 2048, 700, seed + 2, 1}, Path::Fused, Reason::None, prepared);
      check(h, {op, 2048, 512, 512, seed + 3}, Path::Native, Reason::Shape, prepared);
      check(h, {op, 4096, 1024, 256, seed + 4}, Path::Native, Reason::Shape, prepared);
      check(h, {op, 7, 5, 3, seed + 5, 1}, Path::Native, Reason::Shape, prepared);
      check(h, {op, 2048, 1024, 512, seed + 6, 0, 1, 1}, Path::Native, Reason::Range, prepared);
      check(h, {op, 2048, 1024, 512, seed + 7, 0, 1, 0}, Path::Native, Reason::Range, prepared);
      check(h, {op, 2048, 1024, 512, seed + 8, 0, 0, 2}, Path::Native, Reason::Range, prepared);
      for (bool in_a : {true, false}) {
        Problem bad{op, 2048, 1024, 512, seed + 9};
        (in_a ? bad.A : bad.B)[777] = in_a ? NAN : INFINITY;
        // NaN payloads are cuBLAS's own; the reference is the same call.
        check(h, bad, Path::Native, Reason::NonFinite, prepared);
      }
    }
  puts("PASS 44 calls: the way they went, and C bit by bit");
}
static void test_empty(fp32::Handle *h) {
  const Floats x(64, 1);
  const Dev A(x), B(x), C(64);
  OK(run(h, 0, 'T', 0, 4, 4, A.p, 4, B.p, 4, C.p, 4));
  went(h, Path::Empty, Reason::None);
  OK(run(h, 0, 'N', 4, 0, 4, A.p, 4, B.p, 1, C.p, 1));
  for (uint32_t v : C.read())
    REQUIRE(v == kCanary);
  OK(run(h, 0, 'T', 4, 5, 0, nullptr, 1, nullptr, 1, C.p, 8)); // no terms: +0
  went(h, Path::Empty, Reason::None);
  const auto c = C.read();
  for (int i = 0; i < 64; ++i)
    REQUIRE(c[size_t(i)] == (i < 32 && i % 8 < 5 ? 0 : kCanary));
  puts("PASS empty products");
}
static void test_arguments(fp32::Handle *h) {
  const Dev A(size_t(64)), C(size_t(64));
  auto bad = [&](Status s) { REQUIRE(s == Status::InvalidValue && last_call(h).path == Path::None); };
  bad(run(h, 0, 'C', 4, 4, 4, A.p, 4, A.p, 4, C.p, 4));
  bad(run(h, 0, 'T', -1, 4, 4, A.p, 4, A.p, 4, C.p, 4));
  bad(run(h, 0, 'T', 4, 4, 4, A.p, 3, A.p, 4, C.p, 4));
  bad(run(h, 0, 'T', 4, 5, 4, A.p, 4, A.p, 3, C.p, 5));
  bad(run(h, 0, 'N', 4, 5, 4, A.p, 4, A.p, 4, C.p, 5));
  bad(run(h, 0, 'T', 4, 5, 4, A.p, 4, A.p, 4, C.p, 4));
  bad(run(h, 0, 'T', 4, 4, 4, nullptr, 4, A.p, 4, C.p, 4));
  bad(run(h, 0, 'T', 4, 4, 4, A.p, 4, nullptr, 4, C.p, 4));
  bad(run(h, 0, 'T', 4, 4, 4, A.p, 4, A.p, 4, nullptr, 4));
  bad(run_prepared(h, 0, 'T', 4, A.p, 4, nullptr, C.p, 4));
  fp32::Prepared *w;
  for (const char *ops : {"", "X", "TX"})
    REQUIRE(prepare(h, 0, ops, 4, 4, A.p, 4, &w) == Status::InvalidValue && !w);
  REQUIRE(prepare(h, 0, "T", 4, 4, A.p, 3, &w) == Status::InvalidValue && !w);
  REQUIRE(prepare(h, 0, "T", 4, 4, nullptr, 4, &w) == Status::InvalidValue && !w);
  fp32::Handle *other;
  OK(create(&other));
  OK(prepare(other, 0, "T", 4, 4, A.p, 4, &w));
  bad(run_prepared(h, 0, 'T', 4, A.p, 4, w, C.p, 4)); // of another handle
  OK(destroy(w));
  OK(destroy(other));
  REQUIRE(fp32::run(nullptr, 0, 'T', 4, 4, 4, A.p, 4, A.p, 4, C.p, 4) == Status::InvalidValue);
  for (uint32_t v : C.read())
    REQUIRE(v == kCanary);
  puts("PASS bad arguments: refused, C untouched");
}
// One weight for the forward product and the input gradient; again after it has changed.
static void test_weight(fp32::Handle *h) {
  const int64_t m = 2304, rows = 1024, cols = 1100;
  Problem fwd('T', m, rows, cols, 70), grad('N', m, cols, rows, 80);
  grad.B = fwd.B; // the same W, rows x cols
  const Dev X(fwd.A), G(grad.A), W(fwd.B);
  fp32::Prepared *both, *one;
  for (int round = 0; round < 2; ++round) {
    OK(prepare(h, 0, "TN", rows, cols, W.p, cols, &both));
    OK(prepare(h, 0, "T", rows, cols, W.p, cols, &one));
    const size_t half = size_t(3 * rows * sm120::fp32::pitch_of(cols) + 4 * rows);
    REQUIRE(prepared_bytes(one) == (ours ? half : 0));
    REQUIRE(prepared_bytes(both) == (ours ? half + size_t(3 * cols * sm120::fp32::pitch_of(rows) + 4 * cols) : 0));
    for (const fp32::Prepared *w : {both, one}) { // `one` packs W for the gradient in the call
      const Dev Y(fwd.size()), D(grad.size());
      OK(run_prepared(h, 0, 'T', m, X.p, cols, w, Y.p, rows));
      went(h, Path::Fused, Reason::None);
      OK(run_prepared(h, 0, 'N', m, G.p, rows, w, D.p, cols));
      went(h, Path::Fused, Reason::None);
      REQUIRE(Y.read() == (ours ? fused(fwd, X, W) : native(fwd, X, W)));
      REQUIRE(D.read() == (ours ? fused(grad, G, W) : native(grad, G, W)));
    }
    OK(destroy(both));
    OK(destroy(one));
    fwd.B = grad.B = random(size_t(rows), size_t(cols), size_t(cols), 90);
    W.put(fwd.B);
  }
  puts("PASS one weight for forward and gradient, prepared again after a change");
}
// Calls on two streams share the workspace, which grows on the way.
static void test_streams(fp32::Handle *) {
  fp32::Handle *h;
  OK(create(&h));
  cudaStream_t s[2];
  for (auto &x : s)
    REQUIRE(!cudaStreamCreate(&x));
  const Problem p[3] = {{'T', 2048, 1024, 512, 100}, {'N', 2048, 1100, 900, 110}, {'T', 3000, 1500, 600, 120}};
  const Dev A[3] = {Dev(p[0].A), Dev(p[1].A), Dev(p[2].A)}, B[3] = {Dev(p[0].B), Dev(p[1].B), Dev(p[2].B)};
  std::vector<uint32_t> want[3];
  for (int i = 0; i < 3; ++i)
    want[i] = ours ? fused(p[i], A[i], B[i]) : native(p[i], A[i], B[i]);
  std::vector<std::unique_ptr<Dev>> C;
  for (int i = 0; i < 24; ++i) {
    const Problem &q = p[i < 6 ? i / 2 : i % 3];
    const int at = int(&q - p);
    C.push_back(std::make_unique<Dev>(q.size()));
    OK(run(h, s[i % 2], q.op, q.m, q.n, q.k, A[at].p, q.lda, B[at].p, q.ldb, C.back()->p, q.ldc));
    went(h, Path::Fused, Reason::None);
  }
  for (int i = 0; i < 24; ++i)
    REQUIRE(C[size_t(i)]->read() == want[i < 6 ? i / 2 : i % 3]);
  OK(destroy(h));
  for (auto x : s)
    REQUIRE(!cudaStreamDestroy(x));
  puts("PASS 24 calls on two streams, one workspace");
}
static void test_limits(fp32::Handle *h) {
  const Problem p('T', 2048, 1024, 512, 130);
  const Dev A(p.A), B(p.B);
  OK(set_workspace_limit(h, 1 << 20));
  check(h, p, Path::Native, Reason::Workspace, false);
  OK(set_workspace_limit(h, 0));
  check(h, p, Path::Fused, Reason::None, false);
  // Graph capture: no waiting, so native.
  const Dev C(p.size());
  cudaStream_t s;
  cudaGraph_t graph;
  cudaGraphExec_t exec;
  REQUIRE(!cudaStreamCreate(&s) && !cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
  OK(run(h, s, p.op, p.m, p.n, p.k, A.p, p.lda, B.p, p.ldb, C.p, p.ldc));
  went(h, Path::Native, Reason::Capture);
  fp32::Prepared *w;
  REQUIRE(prepare(h, s, "T", p.n, p.k, B.p, p.ldb, &w) == Status::NotSupported && !w);
  REQUIRE(!cudaStreamEndCapture(s, &graph) && !cudaGraphInstantiate(&exec, graph, 0) && !cudaGraphLaunch(exec, s));
  REQUIRE(C.read() == native(p, A, B));
  REQUIRE(!cudaGraphExecDestroy(exec) && !cudaGraphDestroy(graph) && !cudaStreamDestroy(s));
  puts("PASS workspace limit and graph capture go native");
}
// Alone on the GPU: with the memory gone the call is native, and fused again afterwards.
static void test_no_memory() {
  const Problem p('T', 2048, 1024, 512, 140);
  const Dev A(p.A), B(p.B), C(p.size());
  const auto want = ours ? fused(p, A, B) : native(p, A, B), plain = native(p, A, B);
  fp32::Handle *h;
  OK(create(&h));
  std::vector<void *> hog;
  for (size_t size = size_t(1) << 30; size >= size_t(1) << 20; size /= 2)
    for (void *x; !cudaMalloc(&x, size);)
      hog.push_back(x);
  OK(run(h, 0, p.op, p.m, p.n, p.k, A.p, p.lda, B.p, p.ldb, C.p, p.ldc));
  went(h, Path::Native, Reason::Workspace);
  fp32::Prepared *w;
  OK(prepare(h, 0, "T", p.n, p.k, B.p, p.ldb, &w));
  REQUIRE(prepared_bytes(w) == 0 && C.read() == plain);
  for (void *x : hog)
    REQUIRE(!cudaFree(x));
  OK(run(h, 0, p.op, p.m, p.n, p.k, A.p, p.lda, B.p, p.ldb, C.p, p.ldc));
  went(h, Path::Fused, Reason::None);
  REQUIRE(C.read() == want);
  OK(run_prepared(h, 0, p.op, p.m, A.p, p.lda, w, C.p, p.ldc)); // decided when it was prepared
  went(h, Path::Native, Reason::Workspace);
  OK(destroy(w));
  OK(destroy(h));
  printf("PASS memory exhausted (%zu blocks held): native, and fused again afterwards\n", hog.size());
}
int main(int argc, char **argv) {
  const bool small = argc > 1 && !std::strcmp(argv[1], "--memcheck");
  int device = 0, major = 0;
  REQUIRE(!cudaGetDevice(&device) && !cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
  ours = major == 12;
  if (argc > 1 && !std::strcmp(argv[1], "alone"))
    return test_no_memory(), 0;
  fp32::Handle *h;
  OK(create(&h));
  test_arguments(h);
  test_empty(h);
  test_limits(h);
  test_weight(h);
  if (!small) {
    test_paths(h);
    test_streams(h);
  }
  OK(destroy(h));
  printf("ALL SGEMM TESTS PASSED%s\n", ours ? "" : " (native only: no SM120)");
}
