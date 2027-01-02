#pragma once
// Device-side decisions of a FixedPlan (B-book Task 19) and the residue sum of
// K panels.
#include "arithmetic/rounding/epilogue.h"
#include "dispatcher/planner/planner.h"
#include <cuda_runtime.h>
namespace residuum::sm120 {
// *ok = 1 if the finished statistics prove the contract for this plan, 2 if they only meet the
// estimate of NativeLevel, else 0.
// The data-independent part (plan_certify_static) is checked on the host.
int guard_check(cudaStream_t s, const dispatch::KernelPlan &p, const Contract &c,
                int64_t k, const dispatch::ProblemStats *stats, int *ok);
// alpha and beta of one call: values, or device addresses if alpha_at is set.
struct Scalars {
  double alpha = 1, beta = 0;
  const double *alpha_at = nullptr, *beta_at = nullptr;
};
// C = epilogue(T, old C) if *ok, else other (nullptr: C is left alone). T and other
// have leading dimension m. The only write to C; old C is read only if beta != 0.
int guard_commit(cudaStream_t s, int64_t m, int64_t n, const int *ok, const double *T,
                 const double *other, const Scalars &x, double *C, int64_t ldc);
// Y = C if beta != 0, else nothing (Y has leading dimension m).
int save_view(cudaStream_t s, int64_t m, int64_t n, const double *C, int64_t ldc,
              const Scalars &x, double *Y);
// C = beta * C, +0 without reading C if beta == 0.
int scale_view(cudaStream_t s, int64_t m, int64_t n, const Scalars &x, double *C,
               int64_t ldc);
// R = (R + X) mod p for canonical planes of `plane` bytes per modulus.
int add_residues(cudaStream_t s, const basis::Table &t, int64_t plane,
                 const uint8_t *X, uint8_t *R);
} // namespace residuum::sm120
