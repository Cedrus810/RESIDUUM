#pragma once
// An operand that was scanned and encoded once (B-book Task 19). The source
// matrix stays in use: the proof of the default contract reads it, and so does
// every fallback. After any change to it the object must be prepared again; the
// library cannot detect that (prepared_validate is a debugging aid).
#include "dispatcher/features/stats.h"
#include <cuda_runtime.h>
#include <cstdint>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>
namespace residuum::runtime {
struct Prepared {
  int device, role; // role 0: op(A), 1: op(B)
  int trans;
  int64_t count, k; // vectors (M or N) and their length
  const double *X;
  int64_t rows, cols, ld;
  int s, q; // planes and bits per element
  uint64_t generation;
  // One device allocation.
  void *memory;
  int8_t *planes; // [(l * count + v) * k + h]
  int32_t *exp;
  dispatch::VecNorm *norms;
  dispatch::SideStats *side;
  size_t bytes;
  dispatch::SideStats host_side;
  cudaEvent_t ready;
  std::shared_ptr<const int> alive; // expires with the object: BoundCache entries follow it
  // Last use per stream. The only part that calls change: handles are independent, so two
  // threads may use one object at a time.
  mutable std::mutex lock;
  mutable std::vector<std::pair<cudaStream_t, cudaEvent_t>> uses;
};
} // namespace residuum::runtime
