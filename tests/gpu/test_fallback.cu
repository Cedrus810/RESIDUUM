// B-book Task 19, SyncPlan part: native fallback is bit-identical to a direct
// native call, M/N blocks are bit-identical to one block, and exhausted device
// memory degrades instead of failing.
#include "common/generators.h"
#include "dgemm_test_util.h"
using namespace residuum;
using namespace residuum::dispatch;
using residuum::test::Family;
using residuum::test::generate;

struct Problem {
  int64_t m, n, k;
  char ta, tb;
  HostMat A, B, C;
};
static Problem make(Family f, double phi, int m, int n, int k, char ta, char tb,
                    int seed) {
  auto p = generate(f, m, k, n, seed, phi);
  auto put = [](const std::vector<double> &x, int64_t r, int64_t c, bool t,
                int64_t extra) {
    HostMat h(t ? c : r, t ? r : c, (t ? c : r) + extra, kQnan);
    for (int64_t j = 0; j < c; ++j)
      for (int64_t i = 0; i < r; ++i)
        t ? h.set(j, i, x[size_t(i + j * r)]) : h.set(i, j, x[size_t(i + j * r)]);
    return h;
  };
  Problem q{m, n, k, ta, tb, put(p.a, m, k, op_is_t(ta), 1),
            put(p.b, k, n, op_is_t(tb), 2), HostMat(m, n, m + 3, kCanary)};
  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<double> u(-1, 1);
  for (int64_t j = 0; j < n; ++j)
    for (int64_t i = 0; i < m; ++i)
      q.C.set(i, j, u(rng));
  return q;
}
static std::vector<uint64_t> run(const Problem &p, const DgemmPlan &plan,
                                 double alpha, double beta, DgemmDiag &d,
                                 int want = 0) {
  DevBuf a(p.A.bits, 1), b(p.B.bits, 1), c(p.C.bits, 1);
  int rc = dgemm(nullptr, plan, p.ta, p.tb, p.m, p.n, p.k, alpha, a.ptr, p.A.ld,
                 b.ptr, p.B.ld, beta, c.ptr, p.C.ld, &d);
  CUDA_OK(cudaDeviceSynchronize());
  if (rc != want)
    fprintf(stderr, "rc=%d want=%d reason=%d shape=(%lld,%lld,%lld) V%d\n", rc,
            want, int(d.kernel_plan.fallback_reason), (long long)p.m,
            (long long)p.n, (long long)p.k, int(plan.variant));
  REQUIRE(rc == want);
  return c.read();
}
static std::vector<uint64_t> direct(NativeBlas *h, const Problem &p,
                                    double alpha, double beta) {
  DevBuf a(p.A.bits, 1), b(p.B.bits, 1), c(p.C.bits, 1);
  REQUIRE(!native_dgemm(h, nullptr, op_is_t(p.ta), op_is_t(p.tb), p.m, p.n, p.k,
                        alpha, a.ptr, p.A.ld, b.ptr, p.B.ld, beta, c.ptr,
                        p.C.ld));
  CUDA_OK(cudaDeviceSynchronize());
  return c.read();
}
static const char kOps[][2] = {{'N', 'N'}, {'T', 'N'}, {'N', 'T'}, {'T', 'T'}};
static const double kAb[][2] = {{1, 0}, {-2.5, 0}, {0.3, -1.7}};

static void test_native() {
  NativeBlas *lib, *ref; // separate handles
  REQUIRE(!native_create(&lib, 0) && !native_create(&ref, 0));
  int count = 0;
  for (auto &op : kOps)
    for (auto &ab : kAb)
      for (int kind = 0; kind < 3; ++kind) {
        Problem p = make(kind == 1 ? Family::Phi : Family::Uniform, 12, 129, 65,
                         kind == 1 ? 1000 : 130, op[0], op[1], 1900 + count);
        Contract c;
        RejectReason why = RejectReason::PBasisExhausted;
        if (kind == 0) {
          p.A.set(3, 5, NAN);
          p.B.set(7, 11, INFINITY);
          why = RejectReason::NonFinite;
        } else if (kind == 2) {
          c.workspace_limit = 1;
          why = RejectReason::Workspace;
        }
        DgemmPlan plan;
        plan.contract = &c;
        plan.native = lib;
        DgemmDiag d;
        auto got = run(p, plan, ab[0], ab[1], d);
        REQUIRE(d.path == DgemmPath::Native &&
                d.kernel_plan.scheme == Scheme::Native &&
                d.kernel_plan.fallback_reason == why);
        compare_c(got, direct(ref, p, ab[0], ab[1]), "native", p.m, p.n, p.k);
        // Without a native handle the same call fails and leaves C alone.
        plan.native = nullptr;
        got = run(p, plan, ab[0], ab[1], d,
                  int(kind == 0 ? M1Status::NonFinite : M1Status::PlanRejected));
        compare_c(got, p.C.bits, "no handle", p.m, p.n, p.k);
        ++count;
      }
  REQUIRE(!native_destroy(lib) && !native_destroy(ref));
  printf("PASS native fallback == direct native call (%d cases: NaN/Inf, "
         "unprovable, workspace)\n",
         count);
}

static void test_blocks(bool small) {
  int count = 0, most = 0;
  const int shapes[][3] = {{300, 700, 129}, {700, 300, 64}, {513, 513, 200}};
  for (auto &sh : shapes)
    for (auto &op : kOps)
      for (M1Variant var : {M1Variant::V0, M1Variant::V1}) {
        auto &ab = kAb[count % 3];
        Problem p = make(count % 2 ? Family::Normal : Family::Uniform, 1, sh[0],
                         sh[1], sh[2], op[0], op[1], 1950 + count);
        Contract c{Accuracy::FastFp64};
        DgemmPlan plan;
        plan.contract = &c;
        plan.variant = var;
        DgemmDiag d;
        auto whole = run(p, plan, ab[0], ab[1], d);
        REQUIRE(d.kernel_plan.block_m == p.m && d.kernel_plan.block_n == p.n);
        DgemmPlan fixed{M1Variant::V0, d.kernel_plan.basis_s, d.kernel_plan.qa,
                        d.kernel_plan.qb};
        if (!small)
          compare_c(whole,
                    expected_c(fixed, p.ta, p.tb, p.m, p.n, p.k, ab[0], p.A, p.B,
                               ab[1], p.C),
                    "whole", p.m, p.n, p.k);
        uint64_t full = d.kernel_plan.workspace_bytes;
        for (int div : {2, 3, 5}) {
          // V1 has no residue planes: a fifth is less than one 128 x 128 block,
          // and the call must be refused.
          if (var == M1Variant::V1 && div == 5) {
            c.workspace_limit = full / 5;
            DgemmDiag b;
            int64_t tile = 128 * 2 * p.k * d.kernel_plan.basis_s;
            REQUIRE(uint64_t(tile) > c.workspace_limit);
            auto got = run(p, plan, ab[0], ab[1], b, int(M1Status::PlanRejected));
            compare_c(got, p.C.bits, "too small", p.m, p.n, p.k);
            continue;
          }
          c.workspace_limit = full / uint64_t(div);
          DgemmDiag b;
          auto got = run(p, plan, ab[0], ab[1], b);
          const auto &kp = b.kernel_plan;
          REQUIRE(b.path == DgemmPath::Emulated &&
                  b.stages.workspace_bytes <= c.workspace_limit);
          int blocks = int(((p.m + kp.block_m - 1) / kp.block_m) *
                           ((p.n + kp.block_n - 1) / kp.block_n));
          REQUIRE(blocks > 1);
          most = blocks > most ? blocks : most;
          compare_c(got, whole, "blocks", p.m, p.n, p.k);
        }
        ++count;
      }
  printf("PASS M/N blocks bit-identical to one block (%d problems x 2-3 limits, "
         "up to %d blocks)\n",
         count, most);
}

// Real exhaustion: leave less free device memory than one full block needs.
static void test_exhaustion() {
  Problem p = make(Family::Uniform, 1, 1500, 1400, 1000, 'N', 'T', 77);
  Contract c;
  DgemmPlan plan;
  plan.contract = &c;
  DgemmDiag d;
  auto whole = run(p, plan, 1.0, 0.0, d);
  size_t free0 = 0, total = 0, free1 = 0;
  CUDA_OK(cudaMemGetInfo(&free0, &total));
  size_t operands = (p.A.bits.size() + p.B.bits.size() + p.C.bits.size()) * 8;
  size_t leave = operands + (size_t(8) << 20) + d.kernel_plan.workspace_bytes / 2;
  void *hog = nullptr;
  REQUIRE(free0 > leave);
  CUDA_OK(cudaMalloc(&hog, free0 - leave));
  for (int i = 0; i < 3; ++i) {
    auto got = run(p, plan, 1.0, 0.0, d);
    REQUIRE(d.path == DgemmPath::Emulated &&
            (d.kernel_plan.block_m < p.m || d.kernel_plan.block_n < p.n));
    compare_c(got, whole, "exhausted", p.m, p.n, p.k);
  }
  cudaFree(hog);
  CUDA_OK(cudaMemGetInfo(&free1, &total));
  REQUIRE(free1 == free0);
  printf("PASS device memory exhaustion degrades to %lld x %lld blocks, same "
         "bits, no leak\n",
         (long long)d.kernel_plan.block_m, (long long)d.kernel_plan.block_n);
}

int main(int argc, char **argv) {
  bool mem = argc > 1 && !std::strcmp(argv[1], "--memcheck");
  test_native();
  test_blocks(mem);
  if (!mem)
    test_exhaustion();
  printf("ALL TASK 19 SYNC TESTS PASSED\n");
}
