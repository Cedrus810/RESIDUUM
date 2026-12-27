#pragma once
// Repairs (ADR-0013): elements of the product that the emulation cannot prove are computed by
// compensated dot products. All pointers are device memory.
#include "arithmetic/rounding/epilogue.h"
#include "dispatcher/features/product_stats.h"
#include "dispatcher/planner/planner.h"
namespace residuum::sm120::repair {
struct Counts {
  uint64_t failing[dispatch::kMaxBudgets]; // elements that budget i leaves unproved
  uint64_t hopeless; // the first so many budgets fail on an element that no dot product can
                     // compute (pair_repairable)
};
// How many elements each budget (ascending) leaves unproved.
int count(cudaStream_t s, int64_t m, int64_t n, int64_t k, const dispatch::ProductCodes &,
          const dispatch::VecNorm *norm_a, const dispatch::VecNorm *norm_b, int shift,
          const dispatch::SplitStats &, const dispatch::RepairBudget *, int budgets, Counts *out);
struct Element {
  int64_t at; // i + j * m
  double value;
};
// The elements that (qa, qb) leaves unproved, in no particular order. list has room for
// `capacity`; *found counts all.
int collect(cudaStream_t s, int64_t m, int64_t n, int64_t k, const dispatch::ProductCodes &,
            const dispatch::VecNorm *norm_a, const dispatch::VecNorm *norm_b, int shift,
            const dispatch::SplitStats &, int qa, int qb, int64_t capacity, uint64_t *found,
            Element *list);
// value = epilogue of the dot product, with the old C if beta != 0: before C is written.
int compute(cudaStream_t s, int ta, int tb, int64_t m, int64_t n, int64_t k, const double *A,
            int64_t lda, const double *B, int64_t ldb, const double *C, int64_t ldc,
            const arith::Epilogue &, int64_t count, Element *list);
// Writes the values into C.
int commit(cudaStream_t s, int64_t m, int64_t count, const Element *list, double *C, int64_t ldc);
} // namespace residuum::sm120::repair
