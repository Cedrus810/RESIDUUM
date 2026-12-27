#pragma once
#include "dispatcher/features/stats.h"
#include <cuda_runtime.h>
namespace residuum::dispatch {
// GPU ProblemStats scan of one operand; which == 0: vectors are rows, 1:
// columns of the column-major X. norms: device scratch, one per vector.
// parts: device scratch of row_parts(rows, cols) entries, only read for which == 0.
// out: device memory, equals side_stats_host field by field for finite input.
inline int64_t row_parts(int64_t rows, int64_t cols) {
  return rows * ((cols + kRowChunk - 1) / kRowChunk);
}
int scan_side_stats(cudaStream_t s, int which, int64_t rows, int64_t cols,
                    const double *X, int64_t ld, VecNorm *norms,
                    SideStats *out, VecNorm *parts);
// The same for one or two operands with as few launches as possible: vectors that are columns
// share one launch, and so do the final reductions. Every out must be zero on entry; the
// operands may share `parts`.
struct SideScan {
  int which;
  int64_t rows, cols;
  const double *X;
  int64_t ld;
  VecNorm *norms;
  SideStats *out;
  // Complex operands, interleaved, seen as real matrices with twice the rows. pair (which ==
  // 0 only): rows 2v and 2v + 1 together are vector v. copies: the norms of vector v go to
  // copies * v ... copies * v + copies - 1, for a real form that has the vector that often.
  int pair = 0, copies = 1;
};
int scan_sides(cudaStream_t s, const SideScan *sides, int count, VecNorm *parts);
// L2 exponents for bit budget q from the scanned norms (no data access).
// split: the ADR-0012 scale, not raised to the lowest set bit.
int vector_exponents(cudaStream_t s, int64_t count, const VecNorm *norms, int q,
                     int32_t *exp, bool split = false);
// Outlier split of both operands (split_host): dense norms, up to kOutliers
// entries per vector (index -1 = unused, order unspecified), the statistics of
// the dense part and the largest gap. All outputs are device memory. all.out holds the
// statistics of the whole operand on entry; its nonfinite flag is kept. *gap is zero on
// entry. *outliers becomes kOutliers.
struct SideSplit {
  SideScan all; // norms and out of scan_sides; one row or column per vector
  VecNorm *dense;
  int32_t *index;
  uint64_t *value;
  int32_t *gap;
};
int split_sides(cudaStream_t s, const SideSplit &a, const SideSplit &b, int32_t *outliers);
} // namespace residuum::dispatch
