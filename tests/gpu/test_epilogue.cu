// B-book Task 17: alpha/beta epilogue semantics (locked table), no read of
// old C when beta == 0, no access to A/B when alpha == 0, literal NaN/Inf
// propagation, and "failure never commits".
#include "dgemm_test_util.h"

static void operands(char ta, char tb, int64_t m, int64_t n, int64_t k,
                     std::mt19937_64 &rng, HostMat &A, HostMat &B, HostMat &C,
                     uint64_t c_fill_override = 0) {
  int64_t ra = op_is_t(ta) ? k : m, ca = op_is_t(ta) ? m : k;
  int64_t rb = op_is_t(tb) ? n : k, cb = op_is_t(tb) ? k : n;
  A = HostMat(ra, ca, std::max<int64_t>(ra, 1) + 1, kQnan);
  B = HostMat(rb, cb, std::max<int64_t>(rb, 1) + 3, kQnan);
  C = HostMat(m, n, std::max<int64_t>(m, 1) + 2, kCanary);
  fill(A, Dist::Uniform, rng);
  fill(B, Dist::Uniform, rng);
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  for (int64_t j = 0; j < n; ++j)
    for (int64_t i = 0; i < m; ++i) {
      if (c_fill_override)
        C.bits[size_t(i + j * C.ld)] = c_fill_override;
      else
        C.set(i, j, u(rng));
    }
}

static void test_table(const PathCase &var) {
  DgemmPlan plan = var.plan();
  std::mt19937_64 rng(1701);
  // Locked table rows: (1,0), (a,0), (a,1), (a,b), (0,0), (0,1), (0,b).
  const double ab[][2] = {{1.0, 0.0},  {-2.5, 0.0}, {0.3, 1.0}, {0.3, -1.7},
                          {1.0, 1.0},  {0.0, 0.0},  {0.0, 1.0}, {0.0, -1.7},
                          {-0.0, 0.0}, {-0.0, 2.0}};
  const int64_t shapes[][3] = {{1, 1, 1}, {33, 129, 64}, {129, 33, 129},
                               {64, 64, 65}};
  const char ops[][2] = {{'N', 'N'}, {'T', 'N'}, {'N', 'T'}, {'T', 'T'}};
  int count = 0;
  for (auto &p : ab)
    for (auto &sh : shapes)
      for (auto &op : ops) {
        HostMat A, B, C;
        operands(op[0], op[1], sh[0], sh[1], sh[2], rng, A, B, C);
        DgemmDiag diag{};
        REQUIRE(run_and_check(plan, op[0], op[1], sh[0], sh[1], sh[2], p[0], A,
                              B, p[1], C, 0, "table", &diag) ==
                int(M1Status::Ok));
        DgemmPath want = p[0] != 0.0 ? DgemmPath::Emulated
                         : p[1] == 1.0 ? DgemmPath::QuickReturn
                                       : DgemmPath::BetaOnly;
        REQUIRE(diag.path == want);
        ++count;
      }
  printf("PASS %s epilogue table (%d cases: 10 (alpha,beta) x 4 shapes x 4 "
         "ops, incl. alpha=-0.0)\n",
         var.name, count);
}

static void test_beta0_never_reads_c(const PathCase &var) {
  DgemmPlan plan = var.plan();
  std::mt19937_64 rng(1702);
  for (double alpha : {1.0, -2.5, 0.0}) {
    HostMat A, B, C;
    operands('N', 'N', 65, 33, 129, rng, A, B, C, kQnan);
    DevBuf dA(A.bits, 0), dB(B.bits, 0), dC(C.bits, 0);
    REQUIRE(dgemm(nullptr, plan, 'N', 'N', 65, 33, 129, alpha, dA.ptr, A.ld,
                  dB.ptr, B.ld, 0.0, dC.ptr, C.ld) == int(M1Status::Ok));
    CUDA_OK(cudaDeviceSynchronize());
    auto got = dC.read();
    for (int64_t j = 0; j < 33; ++j)
      for (int64_t i = 0; i < 65; ++i)
        REQUIRE(!is_nan_bits(got[size_t(i + j * C.ld)]));
    compare_c(got,
              expected_c(plan, 'N', 'N', 65, 33, 129, alpha, A, B, 0.0, C),
              "beta0", 65, 33, 129);
  }
  printf("PASS %s beta=0 with NaN old C -> no NaN (alpha 1, -2.5, 0)\n",
         var.name);
}

static void test_alpha0_no_ab() {
  DgemmPlan plan{};
  std::mt19937_64 rng(1703);
  for (double alpha : {0.0, -0.0})
    for (double beta : {0.0, 1.0, 0.5}) {
      HostMat A, B, C;
      operands('N', 'N', 40, 24, 16, rng, A, B, C);
      DevBuf dC(C.bits, 0);
      REQUIRE(dgemm(nullptr, plan, 'N', 'N', 40, 24, 16, alpha, nullptr, A.ld,
                    nullptr, B.ld, beta, dC.ptr, C.ld) == int(M1Status::Ok));
      CUDA_OK(cudaDeviceSynchronize());
      auto got = dC.read();
      compare_c(got,
                expected_c(plan, 'N', 'N', 40, 24, 16, alpha, A, B, beta, C),
                "alpha0", 40, 24, 16);
      if (beta == 1.0)
        REQUIRE(std::memcmp(got.data(), C.bits.data(),
                            got.size() * sizeof(uint64_t)) == 0);
    }
  printf("PASS alpha=+-0 with null A/B (beta 0 / 1 byte-identical / 0.5)\n");
}

static void test_nonfinite_scalars(const PathCase &var) {
  DgemmPlan plan = var.plan();
  std::mt19937_64 rng(1704);
  const double inf = INFINITY, nan = NAN;
  const double ab[][2] = {{nan, 0.0}, {nan, 1.0}, {1.0, nan}, {2.0, inf},
                          {inf, 0.0}, {-inf, 2.0}, {0.0, nan}, {0.0, inf},
                          {nan, nan}};
  for (auto &p : ab) {
    HostMat A, B, C;
    operands('T', 'N', 33, 17, 64, rng, A, B, C);
    // One exact-zero product row so that Inf * 0 = NaN is exercised.
    for (int64_t h = 0; h < 64; ++h)
      A.set(h, 0, 0.0);
    REQUIRE(run_and_check(plan, 'T', 'N', 33, 17, 64, p[0], A, B, p[1], C, 0,
                          "nonfinite-scalar") == int(M1Status::Ok));
  }
  printf("PASS %s NaN/Inf alpha/beta follow the literal table\n",
         var.name);
}

static void test_failure_never_commits(const PathCase &var) {
  DgemmPlan plan = var.plan();
  std::mt19937_64 rng(1705);
  for (double beta : {0.5, 0.0}) {
    HostMat A, B, C;
    operands('N', 'T', 33, 17, 64, rng, A, B, C);
    A.set(5, 7, NAN);
    REQUIRE(run_and_check(plan, 'N', 'T', 33, 17, 64, 1.5, A, B, beta, C, 0,
                          "nonfinite-input") == int(M1Status::NonFinite));
    operands('T', 'T', 33, 17, 64, rng, A, B, C);
    B.set(3, 2, -INFINITY);
    REQUIRE(run_and_check(plan, 'T', 'T', 33, 17, 64, 1.5, A, B, beta, C, 0,
                          "inf-input") == int(M1Status::NonFinite));
  }
  // Uncertifiable plan (s = 2, forced q) -> PlanRejected, C unchanged.
  {
    HostMat A, B, C;
    operands('N', 'N', 4, 4, 4, rng, A, B, C);
    for (int64_t j = 0; j < 4; ++j)
      for (int64_t i = 0; i < 4; ++i) {
        A.set(i, j, j == 0 ? 1023.0 : std::ldexp(1.0, -10));
        B.set(i, j, i == 0 ? 1023.0 : std::ldexp(1.0, -10));
      }
    DgemmPlan bad{var.variant, 2, 20, 20};
    bad.strassen = var.strassen;
    REQUIRE(run_and_check(bad, 'N', 'N', 4, 4, 4, 1.0, A, B, 0.5, C, 0,
                          "reject") == int(M1Status::PlanRejected));
  }
  printf("PASS %s failure never commits (NaN/Inf input, beta 0.5/0; "
         "PlanRejected)\n",
         var.name);
}

int main(int argc, char **argv) {
  if (argc >= 2 && std::strcmp(argv[1], "--memcheck") == 0) {
    std::mt19937_64 rng(1709);
    for (const PathCase &var : kPaths)
      for (auto p : {std::pair{-2.5, 0.0}, std::pair{0.3, -1.7}}) {
        HostMat A, B, C;
        operands('T', 'T', 65, 33, 129, rng, A, B, C);
        REQUIRE(run_and_check(var.plan(), 'T', 'T', 65, 33, 129,
                              p.first, A, B, p.second, C, 1, "memcheck") ==
                int(M1Status::Ok));
      }
    test_alpha0_no_ab();
    printf("PASS memcheck subset\n");
    return 0;
  }
  for (const PathCase &var : kPaths) {
    test_table(var);
    test_beta0_never_reads_c(var);
    test_nonfinite_scalars(var);
    test_failure_never_commits(var);
  }
  test_alpha0_no_ab();
  printf("ALL TASK 17 TESTS PASSED\n");
  return 0;
}
