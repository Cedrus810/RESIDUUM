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
  float *l2_sq = nullptr; // optional: scaled L2 norm squared sum (|x_h| * 2^-emax)^2
};
int scan_sides(cudaStream_t s, const SideScan *sides, int count, VecNorm *parts,
               float *l2_parts = nullptr);
// L2 exponents for bit budget q from the scanned norms (no data access).
// split: the ADR-0012 scale, not raised to the lowest set bit.
int vector_exponents(cudaStream_t s, int64_t count, const VecNorm *norms, int q,
                     int32_t *exp, bool split = false);
int vector_exponents_pair(cudaStream_t s, int64_t count_a, const VecNorm *norms_a, int qa,
                          int32_t *exp_a, int64_t count_b, const VecNorm *norms_b, int qb,
                          int32_t *exp_b, bool split = false);
// Cauchy-Schwarz per-vector exponents from already-scanned norms and l2_sq (no data access).
int vector_exponents_cs_pair(cudaStream_t s, int64_t count_a, const VecNorm *norms_a,
                             const float *l2_a, int32_t *exp_a, int64_t count_b,
                             const VecNorm *norms_b, const float *l2_b, int32_t *exp_b,
                             float log2_R);
// One-pass per-vector Cauchy-Schwarz L2 norm (unbiased emax, scaled s2 = sum (|x_h|*2^-emax)^2).
struct CsNorm {
  int32_t emax; // unbiased exponent, or INT32_MIN if vector is all zero
  float s2;     // scaled sum of squares, 0.0f if zero
};
int scan_cs_norms(cudaStream_t s, int which, int64_t rows, int64_t cols, const double *X,
                  int64_t ld, CsNorm *out_norms, uint32_t *nonzero, uint32_t *nonfinite,
                  void *scratch);
int vector_exponents_cs_norms(cudaStream_t s, int64_t count_a, const CsNorm *cs_a, int32_t *exp_a,
                              int64_t count_b, const CsNorm *cs_b, int32_t *exp_b, float log2_R);

// One-pass per-vector Cauchy-Schwarz exponent scan (no host sync).
// Writes exp[v] so that ||quant(vec_v)||_2 <= 2^log2_R for every vector.
// scratch: device memory of at least cs_scratch_bytes(rows, cols) bytes when which == 0.
// nonfinite: optional device uint32_t flag (caller zeroes before launch); set to 1 if any
// NaN or Inf is seen. When null, non-finite inputs are ignored (caller must ensure finite data).
int64_t cs_scratch_bytes(int64_t rows, int64_t cols);
int scan_exponents_cs(cudaStream_t s, int which, int64_t rows, int64_t cols,
                      const double *X, int64_t ld, float log2_R, int32_t *exp,
                      void *scratch, uint32_t *nonfinite = nullptr);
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
