#include "arithmetic/reference/gemm_ref.h"
#include "blas/gemm/dgemm_m1.h"
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <fstream>
#include <random>
#include <string>
#include <vector>

using namespace residuum::arith;
using namespace residuum::blas;
using namespace residuum::sm120;

#define REQUIRE(cond)                                                          \
  do {                                                                         \
    if (!(cond)) {                                                             \
      fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);          \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)

#define CUDA_OK(call)                                                          \
  do {                                                                         \
    cudaError_t err = (call);                                                  \
    if (err != cudaSuccess) {                                                  \
      fprintf(stderr, "CUDA FAIL %s:%d %s: %s\n", __FILE__, __LINE__, #call,   \
              cudaGetErrorString(err));                                        \
      exit(2);                                                                 \
    }                                                                          \
  } while (0)

static void check_v0_vs_ref(const M1Plan &plan, int64_t m, int64_t n, int64_t k,
                            const std::vector<double> &hA, int64_t lda,
                            const std::vector<double> &hB, int64_t ldb,
                            int64_t ldc) {
  const auto &t = *find_basis(plan.s);
  std::vector<uint64_t> refC(size_t(ldc) * size_t(n), 0xdeadbeefcafebabeULL);
  BitBudget q = (plan.qa > 0 && plan.qb > 0) ? BitBudget{plan.qa, plan.qb, true}
                                             : plan_bits(t, k);
  REQUIRE(gemm_with_budget(q, t, m, n, k, hA.data(), lda, hB.data(), ldb,
                           refC.data(), ldc) == RefStatus::Ok);

  double *dA = nullptr, *dB = nullptr, *dC = nullptr;
  CUDA_OK(cudaMalloc(&dA, hA.size() * sizeof(double)));
  CUDA_OK(cudaMalloc(&dB, hB.size() * sizeof(double)));
  CUDA_OK(cudaMalloc(&dC, size_t(ldc) * size_t(n) * sizeof(double)));
  CUDA_OK(cudaMemcpy(dA, hA.data(), hA.size() * sizeof(double),
                     cudaMemcpyHostToDevice));
  CUDA_OK(cudaMemcpy(dB, hB.data(), hB.size() * sizeof(double),
                     cudaMemcpyHostToDevice));
  std::vector<uint64_t> initC(size_t(ldc) * size_t(n), 0xdeadbeefcafebabeULL);
  CUDA_OK(cudaMemcpy(dC, initC.data(), initC.size() * sizeof(uint64_t),
                     cudaMemcpyHostToDevice));

  M1Diag diag{};
  REQUIRE(dgemm_m1(nullptr, plan, m, n, k, dA, lda, dB, ldb, dC, ldc, &diag) ==
          int(M1Status::Ok));

  std::vector<uint64_t> gotC(size_t(ldc) * size_t(n));
  CUDA_OK(cudaMemcpy(gotC.data(), dC, gotC.size() * sizeof(uint64_t),
                     cudaMemcpyDeviceToHost));
  for (size_t idx = 0; idx < gotC.size(); ++idx) {
    if (gotC[idx] != refC[idx]) {
      fprintf(stderr,
              "V0 MISMATCH (%lld,%lld,%lld) idx=%zu got=%016llx want=%016llx\n",
              (long long)m, (long long)n, (long long)k, idx,
              (unsigned long long)gotC[idx], (unsigned long long)refC[idx]);
      exit(1);
    }
  }
  CUDA_OK(cudaFree(dA));
  CUDA_OK(cudaFree(dB));
  CUDA_OK(cudaFree(dC));
}

static void test_golden(const std::string &path, M1Variant var) {
  M1Plan plan{var, 16, {128, 128, 64, 3, 0}, 0, 0};
  std::ifstream f(path);
  REQUIRE(f.good());
  std::string name;
  int m, k, n, count = 0;
  while (f >> name >> m >> k >> n) {
    std::vector<double> a(m * k), b(k * n);
    for (auto *data : {&a, &b})
      for (auto &x : *data) {
        uint64_t v;
        REQUIRE(f >> std::hex >> v);
        x = std::bit_cast<double>(v);
      }
    f >> std::dec;
    check_v0_vs_ref(plan, m, n, k, a, m, b, k, m);
    size_t skip = size_t(m) + n + m + n + m * k + k * n + m * n + m * n +
                  m * n * 16 + m * n;
    std::string tok;
    for (size_t i = 0; i < skip; ++i)
      REQUIRE(f >> tok);
    ++count;
  }
  REQUIRE(count == 16);
  printf("PASS %s golden (%d matrices)\n", var == M1Variant::V1 ? "V1" : "V0",
         count);
}

static void test_shapes_and_distributions(M1Variant var) {
  M1Plan plan{var, 16, {128, 128, 64, 3, 0}, 0, 0};
  std::mt19937_64 rng(181);
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  std::normal_distribution<double> nd(0.0, 1.0);
  const int dims[] = {1, 33, 64, 129};
  for (int m : dims)
    for (int n : dims)
      for (int k : dims) {
        std::vector<double> A(m * k), B(k * n);
        for (auto &v : A) v = u(rng);
        for (auto &v : B) v = u(rng);
        check_v0_vs_ref(plan, m, n, k, A, m, B, k, m + 7);
        for (auto &v : A) v = (u(rng) * 0.5) * std::exp(4.0 * nd(rng));
        for (auto &v : B) v = (u(rng) * 0.5) * std::exp(4.0 * nd(rng));
        check_v0_vs_ref(plan, m, n, k, A, m, B, k, m);
      }
  printf("PASS %s shapes (64 x uniform+ldc_pad & phi=4)\n",
         var == M1Variant::V1 ? "V1" : "V0");
}

static void test_edges_and_large_k(M1Variant var) {
  M1Plan plan{var, 16, {128, 128, 64, 3, 0}, 0, 0};
  std::mt19937_64 rng(182);
  std::uniform_real_distribution<double> u(-1.0, 1.0);

  // 1. Subnormal output & near-overflow output
  {
    int m = 16, n = 16, k = 32;
    std::vector<double> A(m * k), B(k * n);
    for (auto &v : A) v = std::ldexp(u(rng), -530);
    for (auto &v : B) v = std::ldexp(u(rng), -530);
    check_v0_vs_ref(plan, m, n, k, A, m, B, k, m);

    for (auto &v : A) v = std::ldexp(u(rng), 512);
    for (auto &v : B) v = std::ldexp(u(rng), 512);
    check_v0_vs_ref(plan, m, n, k, A, m, B, k, m);
  }
  // 2. Large K = 140000 (crosses safe_k = 133144)
  {
    int64_t k = 140000;
    std::vector<double> A(k, 127.0), B(2 * k, 127.0);
    std::fill(B.begin() + k, B.end(), -127.0);
    check_v0_vs_ref(plan, 1, 2, k, A, 1, B, k, 1);
  }
  // 3. Non-finite & insufficient P -> C untouched
  {
    std::vector<double> A(16, 1.0), B(16, 1.0);
    B[3] = NAN;
    double *dA = nullptr, *dB = nullptr, *dC = nullptr;
    CUDA_OK(cudaMalloc(&dA, 16 * sizeof(double)));
    CUDA_OK(cudaMalloc(&dB, 16 * sizeof(double)));
    CUDA_OK(cudaMalloc(&dC, 16 * sizeof(double)));
    CUDA_OK(cudaMemcpy(dA, A.data(), 16 * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(dB, B.data(), 16 * sizeof(double), cudaMemcpyHostToDevice));
    std::vector<uint64_t> canary(16, 0x1122334455667788ULL), got(16);
    CUDA_OK(cudaMemcpy(dC, canary.data(), 16 * sizeof(uint64_t), cudaMemcpyHostToDevice));
    REQUIRE(dgemm_m1(nullptr, plan, 4, 4, 4, dA, 4, dB, 4, dC, 4) ==
            int(M1Status::NonFinite));
    CUDA_OK(cudaMemcpy(got.data(), dC, 16 * sizeof(uint64_t), cudaMemcpyDeviceToHost));
    REQUIRE(got == canary);

    A[0] = 1023.0;
    A[4] = std::ldexp(1.0, -10);
    B[0] = 1023.0;
    B[1] = std::ldexp(1.0, -10);
    B[3] = 1.0;
    CUDA_OK(cudaMemcpy(dA, A.data(), 16 * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(dB, B.data(), 16 * sizeof(double), cudaMemcpyHostToDevice));
    M1Plan bad_plan{M1Variant::V0, 2, {64, 32, 64, 2, 0}, 20, 20};
    REQUIRE(dgemm_m1(nullptr, bad_plan, 4, 4, 4, dA, 4, dB, 4, dC, 4) ==
            int(M1Status::PlanRejected));
    CUDA_OK(cudaMemcpy(got.data(), dC, 16 * sizeof(uint64_t), cudaMemcpyDeviceToHost));
    REQUIRE(got == canary);
    CUDA_OK(cudaFree(dA));
    CUDA_OK(cudaFree(dB));
    CUDA_OK(cudaFree(dC));
  }
  printf("PASS %s edges (subnormal, near-overflow, K=140000, reject C untouched)\n",
         var == M1Variant::V1 ? "V1" : "V0");
}

int main(int argc, char **argv) {
  if (argc >= 2 && std::strcmp(argv[1], "--memcheck-v1") == 0) {
    M1Plan plan{M1Variant::V1, 16, {64, 32, 64, 3, 0}, 0, 0};
    std::mt19937_64 rng(189);
    std::uniform_real_distribution<double> u(-1.0, 1.0);
    int m = 65, n = 65, k = 129;
    std::vector<double> A(m * k), B(k * n);
    for (auto &v : A) v = u(rng);
    for (auto &v : B) v = u(rng);
    check_v0_vs_ref(plan, m, n, k, A, m, B, k, m + 7);
    printf("PASS memcheck V1 65x65x129\n");
    return 0;
  }
  std::string golden = argc >= 2
                           ? argv[1]
                           : "tests/integer_oracle/golden/gemm_cases/matrices.txt";
  for (M1Variant var : {M1Variant::V0, M1Variant::V1}) {
    test_golden(golden, var);
    test_shapes_and_distributions(var);
    test_edges_and_large_k(var);
  }
  printf("ALL TASK 11 V0 + TASK 12 V1 TESTS PASSED\n");
  return 0;
}
