#pragma once
// Measured time model behind RejectReason::SmallProblem. Written by
// tools/autotune/fit.py from benchmarks/gemm/crossover.cu; without a data file the
// rule is off. Pure host functions.
#include "dispatcher/planner/planner.h"
#include <string>
namespace residuum::dispatch {
struct Tuning {
  std::string device;  // name of the GPU the times were measured on
  std::string version; // of this library
  double ours[3];      // ms: call, element of op(A) and op(B), element of C
  double native[2];    // ms: call, multiply-add
};
// 0 = ok, 1 = cannot be read, 2 = not a complete data file of this format.
int tuning_load(const char *path, Tuning *out);
// Is native DGEMM expected to be faster on `batch` problems of this shape? Decided
// from the shape alone, before the operands are read. Only NativeCompat may use it:
// the other contracts promise more than native DGEMM does.
bool small_problem(const Tuning &, const ProblemDesc &, const Contract &, int64_t batch = 1);
// Into how many K panels with scales of their own (ADR-0017) the product may be cut and still be
// expected to finish before native DGEMM: every panel is a call that writes all of C, and so is the
// attempt in one piece that comes first.
int64_t scaled_panels_worth(const Tuning &, const ProblemDesc &);
} // namespace residuum::dispatch
