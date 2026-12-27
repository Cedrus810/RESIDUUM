#pragma once
// Sampled accuracy of a product C = op(A) op(B), see docs/bench_protocol.md section 2.
#include <cstdint>
#include <vector>
struct SampleTruth {
  std::vector<int64_t> index; // position of the element in C (column major, ldc = m)
  std::vector<__float128> value, abs_sum;
};
// NN product of square column-major matrices.
SampleTruth sample_truth(const double *A, const double *B, int64_t n, int count);
// op(A)(i, h) = A[i * ai + h * ak], op(B)(h, j) = B[h * bk + j * bj]
SampleTruth sample_truth(const double *A, int64_t ai, int64_t ak, const double *B, int64_t bk,
                         int64_t bj, int64_t m, int64_t n, int64_t k, int count);
void sample_error(const SampleTruth &, const double *C, double *ulp, double *elem);
// Largest |C - AB| / (u |A||B| + ulp(T) / 2), T = AB rounded once: at most 1 if every
// sample keeps the default contract. Infinity if an element of C is not finite, or is
// wrong where the bound is 0.
double sample_contract(const SampleTruth &, const double *C);
