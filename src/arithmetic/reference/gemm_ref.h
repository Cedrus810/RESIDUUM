#pragma once
#include "arithmetic/bounds/plan_bits.h"
#include <vector>
namespace residuum::arith {
enum class RefStatus { Ok, NonFinite, PlanRejected };
template <int N> struct Integer {
  uint32_t limb[N]{};
  bool neg = false;
};
struct RefDebug {
  // Dense column-major storage, one complete plane per modulus.
  std::vector<int> a, b;
  std::vector<bool> exact_a, exact_b;
  std::vector<Integer<4>> X, Y;
  std::vector<int8_t> xr, yr;
  std::vector<uint32_t> residues;
  std::vector<Integer<basis::kMaxLimbs>> Z;
  Certificate certificate{};
};
RefStatus gemm_ref(const basis::Table &, int64_t m, int64_t n, int64_t k,
                   const double *A, int64_t lda, const double *B, int64_t ldb,
                   uint64_t *C, int64_t ldc, RefDebug *dbg = nullptr);
RefStatus gemm_with_budget(BitBudget, const basis::Table &, int64_t m,
                           int64_t n, int64_t k, const double *A, int64_t lda,
                           const double *B, int64_t ldb, uint64_t *C,
                           int64_t ldc, RefDebug *dbg = nullptr);
} // namespace residuum::arith
