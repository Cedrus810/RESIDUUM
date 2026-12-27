// B-book Task 16: transposes, leading dimensions, rectangles, tails,
// misaligned pointers, degenerate shapes, argument errors.
#include "dgemm_test_util.h"

static const char kOps[4][2] = {{'N', 'N'}, {'N', 'T'}, {'T', 'N'}, {'T', 'T'}};

static void make_operands(char ta, char tb, int64_t m, int64_t n, int64_t k,
                          int64_t pa, int64_t pb, int64_t pc, Dist d,
                          std::mt19937_64 &rng, HostMat &A, HostMat &B,
                          HostMat &C, uint64_t pad_ab = kQnan,
                          uint64_t pad_c = kCanary) {
  int64_t ra = op_is_t(ta) ? k : m, ca = op_is_t(ta) ? m : k;
  int64_t rb = op_is_t(tb) ? n : k, cb = op_is_t(tb) ? k : n;
  A = HostMat(ra, ca, std::max<int64_t>(ra, 1) + pa, pad_ab);
  B = HostMat(rb, cb, std::max<int64_t>(rb, 1) + pb, pad_ab);
  C = HostMat(m, n, std::max<int64_t>(m, 1) + pc, pad_c);
  fill(A, d, rng);
  fill(B, d, rng);
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  for (int64_t j = 0; j < n; ++j)
    for (int64_t i = 0; i < m; ++i)
      C.set(i, j, u(rng));
}

static void test_trans_grid(const PathCase &var) {
  DgemmPlan plan = var.plan();
  std::mt19937_64 rng(1601);
  const int dims[] = {1, 33, 64, 129};
  int count = 0;
  for (auto &op : kOps)
    for (int m : dims)
      for (int n : dims)
        for (int k : dims)
          for (Dist d : {Dist::Uniform, Dist::Phi4}) {
            HostMat A, B, C;
            make_operands(op[0], op[1], m, n, k, 0, 0, 0, d, rng, A, B, C);
            REQUIRE(run_and_check(plan, op[0], op[1], m, n, k, 1.0, A, B, 0.0,
                                  C, 0, "trans") == int(M1Status::Ok));
            ++count;
          }
  REQUIRE(count == 512);
  printf("PASS %s trans grid: 4 ops x {1,33,64,129}^3 x {uniform,phi=4} = %d\n",
         var.name, count);
}

static void test_ld_padding_and_offsets(const PathCase &var) {
  DgemmPlan plan = var.plan();
  std::mt19937_64 rng(1602);
  const int64_t shapes[][3] = {{33, 64, 129}, {129, 1, 33}, {64, 129, 64}};
  const int64_t pads[] = {0, 1, 17};
  int count = 0;
  for (auto &op : kOps)
    for (auto &sh : shapes)
      for (int64_t pa : pads)
        for (int64_t pb : pads)
          for (int64_t pc : pads) {
            HostMat A, B, C;
            make_operands(op[0], op[1], sh[0], sh[1], sh[2], pa, pb, pc,
                          Dist::Uniform, rng, A, B, C);
            REQUIRE(run_and_check(plan, op[0], op[1], sh[0], sh[1], sh[2], 1.0,
                                  A, B, 0.0, C, 0, "ld") == int(M1Status::Ok));
            ++count;
          }
  // Pointers offset by 8 bytes (double aligned, not 64-byte aligned).
  for (auto &op : kOps)
    for (auto &sh : shapes) {
      HostMat A, B, C;
      make_operands(op[0], op[1], sh[0], sh[1], sh[2], 1, 17, 1, Dist::Phi4,
                    rng, A, B, C);
      REQUIRE(run_and_check(plan, op[0], op[1], sh[0], sh[1], sh[2], 1.0, A, B,
                            0.0, C, 1, "offset") == int(M1Status::Ok));
      ++count;
    }
  printf("PASS %s ld {min,+1,+17}^3 with NaN/canary padding + 8-byte offsets "
         "(%d cases)\n",
         var.name, count);
}

static void test_degenerate() {
  DgemmPlan plan{};
  DgemmDiag diag{};
  // m == 0 / n == 0: every pointer may be null, nothing is touched.
  REQUIRE(dgemm(nullptr, plan, 'N', 'N', 0, 5, 7, 1.0, nullptr, 1, nullptr, 7,
                0.0, nullptr, 1, &diag) == int(M1Status::Ok));
  REQUIRE(diag.path == DgemmPath::QuickReturn);
  REQUIRE(dgemm(nullptr, plan, 'T', 'N', 5, 0, 7, 1.0, nullptr, 7, nullptr, 7,
                0.5, nullptr, 5, &diag) == int(M1Status::Ok));
  REQUIRE(diag.path == DgemmPath::QuickReturn);
  // k == 0: C = beta * C, A/B are null and never accessed.
  std::mt19937_64 rng(1603);
  for (auto &op : kOps)
    for (double beta : {0.0, 1.0, -2.5}) {
      HostMat A, B, C;
      make_operands(op[0], op[1], 33, 17, 0, 0, 0, 3, Dist::Uniform, rng, A, B,
                    C);
      DevBuf dC(C.bits, 0);
      REQUIRE(dgemm(nullptr, plan, op[0], op[1], 33, 17, 0, 1.0, nullptr, A.ld,
                    nullptr, B.ld, beta, dC.ptr, C.ld,
                    &diag) == int(M1Status::Ok));
      CUDA_OK(cudaDeviceSynchronize());
      REQUIRE(diag.path == (beta == 1.0 ? DgemmPath::QuickReturn
                                        : DgemmPath::BetaOnly));
      compare_c(dC.read(),
                expected_c(plan, op[0], op[1], 33, 17, 0, 1.0, A, B, beta, C),
                "k=0", 33, 17, 0);
    }
  printf("PASS degenerate (m=0, n=0 with null pointers; k=0 x beta "
         "{0,1,-2.5} x 4 ops with null A/B)\n");
}

static void test_invalid_args() {
  DgemmPlan plan{};
  std::mt19937_64 rng(1604);
  HostMat A, B, C;
  make_operands('N', 'N', 16, 16, 16, 0, 0, 0, Dist::Uniform, rng, A, B, C);
  DevBuf dA(A.bits, 0), dB(B.bits, 0), dC(C.bits, 0);
  struct Case {
    char ta, tb;
    int64_t m, n, k, lda, ldb, ldc;
    int arg;
  } cases[] = {
      {'X', 'N', 16, 16, 16, 16, 16, 16, 1},
      {'N', '?', 16, 16, 16, 16, 16, 16, 2},
      {'N', 'N', -1, 16, 16, 16, 16, 16, 3},
      {'N', 'N', 16, -1, 16, 16, 16, 16, 4},
      {'N', 'N', 16, 16, -1, 16, 16, 16, 5},
      {'N', 'N', 16, 16, 16, 15, 16, 16, 8},  // lda < m
      {'T', 'N', 16, 16, 16, 16, 16, 16, 0},  // valid control
      {'T', 'N', 17, 16, 16, 15, 16, 17, 8},  // lda < k for op(A)=A^T
      {'N', 'N', 16, 16, 16, 16, 15, 16, 10}, // ldb < k
      {'N', 'T', 16, 17, 16, 16, 16, 16, 10}, // ldb < n for op(B)=B^T
      {'N', 'N', 16, 16, 16, 16, 16, 15, 13}, // ldc < m
      {'N', 'N', 16, 16, 16, 0, 16, 16, 8},
  };
  for (auto &c : cases) {
    if (c.arg == 0)
      continue;
    DgemmDiag diag{};
    int rc = dgemm(nullptr, plan, c.ta, c.tb, c.m, c.n, c.k, 1.0, dA.ptr, c.lda,
                   dB.ptr, c.ldb, 0.0, dC.ptr, c.ldc, &diag);
    REQUIRE(rc == int(M1Status::InvalidValue));
    REQUIRE(diag.bad_arg == c.arg);
    CUDA_OK(cudaDeviceSynchronize());
    compare_c(dC.read(), C.bits, "invalid", c.m, c.n, c.k);
  }
  // Null A / B / C when they would be accessed.
  DgemmDiag diag{};
  REQUIRE(dgemm(nullptr, plan, 'N', 'N', 16, 16, 16, 1.0, nullptr, 16, dB.ptr,
                16, 0.0, dC.ptr, 16, &diag) == int(M1Status::InvalidValue) &&
          diag.bad_arg == 7);
  REQUIRE(dgemm(nullptr, plan, 'N', 'N', 16, 16, 16, 1.0, dA.ptr, 16, nullptr,
                16, 0.0, dC.ptr, 16, &diag) == int(M1Status::InvalidValue) &&
          diag.bad_arg == 9);
  REQUIRE(dgemm(nullptr, plan, 'N', 'N', 16, 16, 16, 1.0, dA.ptr, 16, dB.ptr,
                16, 0.0, nullptr, 16, &diag) == int(M1Status::InvalidValue) &&
          diag.bad_arg == 12);
  CUDA_OK(cudaDeviceSynchronize());
  compare_c(dC.read(), C.bits, "invalid-null", 16, 16, 16);
  printf("PASS invalid args (xerbla positions 1,2,3,4,5,7,8,9,10,12,13; C "
         "unchanged)\n");
}

// The trailing update of a blocked LU: A, B and C are blocks of one matrix, so their address
// ranges interleave. Same bits as with separate matrices, and nothing else is written.
static void test_blocks_of_one_matrix() {
  const int n = 300, b = 128, r = n - b;
  std::mt19937_64 rng(1224);
  std::normal_distribution<double> d;
  std::vector<double> M(n * n), want = M, got = M;
  for (auto &x : M) x = d(rng);
  double *p, *q;
  const size_t bytes = M.size() * 8;
  CUDA_OK(cudaMalloc(&p, bytes));
  CUDA_OK(cudaMalloc(&q, bytes));
  CUDA_OK(cudaMemcpy(p, M.data(), bytes, cudaMemcpyHostToDevice));
  CUDA_OK(cudaMemcpy(q, M.data(), bytes, cudaMemcpyHostToDevice));
  const DgemmPlan plan{};
  REQUIRE(!dgemm(nullptr, plan, 'N', 'N', r, r, b, -1, p + b, n, p + size_t(b) * n, n, 1,
                 q + b + size_t(b) * n, n));
  REQUIRE(!dgemm(nullptr, plan, 'N', 'N', r, r, b, -1, p + b, n, p + size_t(b) * n, n, 1,
                 p + b + size_t(b) * n, n));
  CUDA_OK(cudaMemcpy(want.data(), q, bytes, cudaMemcpyDeviceToHost));
  CUDA_OK(cudaMemcpy(got.data(), p, bytes, cudaMemcpyDeviceToHost));
  REQUIRE(want != M && !std::memcmp(want.data(), got.data(), bytes));
  cudaFree(p), cudaFree(q);
  printf("PASS blocks of one matrix\n");
}

int main(int argc, char **argv) {
  if (argc >= 2 && std::strcmp(argv[1], "--memcheck") == 0) {
    // Short run for compute-sanitizer: every op, tails, padding, offsets.
    std::mt19937_64 rng(1609);
    for (const PathCase &var : kPaths)
      for (auto &op : kOps) {
        HostMat A, B, C;
        make_operands(op[0], op[1], 65, 33, 129, 1, 17, 1, Dist::Phi4, rng, A,
                      B, C);
        REQUIRE(run_and_check(var.plan(), op[0], op[1], 65, 33,
                              129, 1.0, A, B, 0.0, C, 1, "memcheck") ==
                int(M1Status::Ok));
      }
    test_degenerate();
    test_invalid_args();
    test_blocks_of_one_matrix();
    printf("PASS memcheck subset\n");
    return 0;
  }
  for (const PathCase &var : kPaths) {
    test_trans_grid(var);
    test_ld_padding_and_offsets(var);
  }
  test_degenerate();
  test_invalid_args();
  test_blocks_of_one_matrix();
  printf("ALL TASK 16 TESTS PASSED\n");
  return 0;
}
