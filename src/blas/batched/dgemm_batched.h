#pragma once
// Batched DGEMM (B-book Task 22): D_b = alpha op(A_b) op(B_b) + beta C_b for members
// of one shape. One plan for all: every member keeps its own row and column scales,
// the basis is the smallest that proves the contract for every member. If one member
// cannot be proved (or holds Inf / NaN) the whole batch runs natively. All members go
// through each kernel in one launch; a batch that does not fit the workspace is done
// in parts, with the same bits.
#include "blas/gemm/dgemm.h"
namespace residuum::blas {
// The members of one operand: base + b * stride, or list[b] (device array).
template <class T> struct MembersOf {
  T *base = nullptr;
  int64_t stride = 0;
  T *const *list = nullptr;
#ifdef __CUDACC__
  __host__ __device__
#endif
  T *at(int64_t b) const { return list ? list[b] : base + b * stride; }
};
using MembersIn = MembersOf<const double>;
using MembersOut = MembersOf<double>;
struct BatchedArgs {
  char transa, transb;
  int64_t m, n, k;
  double alpha;
  MembersIn A;
  int64_t lda;
  MembersIn B;
  int64_t ldb;
  double beta;
  MembersOut C;
  int64_t ldc;
  int64_t batch;
};
// Returns M1Status. Waits once for the statistics. diag->bad_arg counts positions as
// in dgemm (1 transa ... 13 ldc), 14 = batch, 15 = strides. trace, tuning: see DgemmPlan.
int dgemm_batched(cudaStream_t s, const Contract &c, NativeBlas *native, const BatchedArgs &x,
                  DgemmDiag *diag, M1Workspace *ws, runtime::CallTrace *trace = nullptr,
                  const dispatch::Tuning *tuning = nullptr);
} // namespace residuum::blas
