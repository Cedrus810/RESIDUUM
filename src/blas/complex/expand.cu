#include "expand.h"
#include "epilogue.h"
namespace residuum::blas {
namespace {
constexpr int kThreads = 256;
// One thread per element of a rows x cols matrix, columns dealt out to the block rows.
bool grid_for(int64_t rows, int64_t cols, dim3 *g) {
  const int64_t x = (rows + kThreads - 1) / kThreads;
  if (rows < 1 || cols < 1 || x > INT32_MAX)
    return false;
  *g = dim3(unsigned(x), unsigned(cols < 65535 ? cols : 65535));
  return true;
}
int launched() { return cudaGetLastError() == cudaSuccess ? 0 : 1; }

// Stored m x k (op = N): out is 2m x 2k, used as it is. Stored k x m (T, C): out is 2k x 2m
// and used transposed. In both cases the element x goes to the 2 x 2 block at (2p, 2q):
//   N:     [ re  -im ]     T:  [  re  im ]     C: T with the sign of im changed
//          [ im   re ]         [ -im  re ]
// upper: sign of the imaginary part at (2p, 2q + 1); the other one is opposite.
__global__ void expand_a_kernel(int64_t rows, int64_t cols, bool negative_upper, const double *A,
                                int64_t lda, double *__restrict__ out) {
  const int64_t p = int64_t(blockIdx.x) * kThreads + threadIdx.x;
  if (p >= rows)
    return;
  for (int64_t q = blockIdx.y; q < cols; q += gridDim.y) {
    const double re = A[2 * (p + q * lda)], im = A[2 * (p + q * lda) + 1];
    const double upper = negative_upper ? -im : im;
    double *left = out + 2 * p + 2 * q * (2 * rows), *right = left + 2 * rows;
    left[0] = re, left[1] = -upper;
    right[0] = upper, right[1] = re;
  }
}
// Stored n x k (T, C): out is n x 2k and used transposed.
__global__ void expand_b_kernel(int64_t rows, int64_t cols, bool conjugate, const double *B,
                                int64_t ldb, double *__restrict__ out) {
  const int64_t p = int64_t(blockIdx.x) * kThreads + threadIdx.x;
  if (p >= rows)
    return;
  for (int64_t q = blockIdx.y; q < cols; q += gridDim.y) {
    const double re = B[2 * (p + q * ldb)], im = B[2 * (p + q * ldb) + 1];
    out[p + 2 * q * rows] = re;
    out[p + (2 * q + 1) * rows] = conjugate ? -im : im;
  }
}
template <bool Read>
__global__ void axpby_kernel(int64_t m, int64_t n, Complex alpha, const double *__restrict__ T,
                             Complex beta, double *__restrict__ C, int64_t ldc) {
  const int64_t i = int64_t(blockIdx.x) * kThreads + threadIdx.x;
  if (i >= m)
    return;
  for (int64_t j = blockIdx.y; j < n; j += gridDim.y) {
    const double *t = T + 2 * (i + j * m);
    double *c = C + 2 * (i + j * ldc);
    Complex d = complex_times(alpha, {t[0], t[1]});
    if constexpr (Read)
      d = complex_plus(d, complex_times(beta, {c[0], c[1]}));
    c[0] = d.re, c[1] = d.im;
  }
}
__global__ void scale_kernel(int64_t m, int64_t n, Complex beta, double *C, int64_t ldc) {
  const int64_t i = int64_t(blockIdx.x) * kThreads + threadIdx.x;
  if (i >= m)
    return;
  for (int64_t j = blockIdx.y; j < n; j += gridDim.y) {
    double *c = C + 2 * (i + j * ldc);
    const Complex d = complex_times(beta, {c[0], c[1]});
    c[0] = d.re, c[1] = d.im;
  }
}
} // namespace

int complex_scale(cudaStream_t s, int64_t m, int64_t n, const double (&beta)[2], double *C,
                  int64_t ldc) {
  dim3 g;
  if (!grid_for(m, n, &g))
    return 1;
  scale_kernel<<<g, kThreads, 0, s>>>(m, n, Complex{beta[0], beta[1]}, C, ldc);
  return launched();
}
int expand_a(cudaStream_t s, char ta, int64_t m, int64_t k, const double *A, int64_t lda,
             double *out, RealView *view) {
  const bool n = ta == 'N';
  const int64_t rows = n ? m : k, cols = n ? k : m;
  dim3 g;
  if (!grid_for(rows, cols, &g))
    return 1;
  expand_a_kernel<<<g, kThreads, 0, s>>>(rows, cols, ta != 'T', A, lda, out);
  *view = {n ? 'N' : 'T', out, 2 * rows};
  return launched();
}
int expand_b(cudaStream_t s, char tb, int64_t n, int64_t k, const double *B, int64_t ldb,
             double *out, RealView *view) {
  if (tb == 'N') {
    *view = {'N', B, 2 * ldb};
    return 0;
  }
  dim3 g;
  if (!grid_for(n, k, &g))
    return 1;
  expand_b_kernel<<<g, kThreads, 0, s>>>(n, k, tb == 'C', B, ldb, out);
  *view = {'T', out, n};
  return launched();
}
int complex_axpby(cudaStream_t s, int64_t m, int64_t n, const double (&alpha)[2], const double *T,
                  const double (&beta)[2], double *C, int64_t ldc) {
  dim3 g;
  if (!grid_for(m, n, &g))
    return 1;
  const Complex a{alpha[0], alpha[1]}, b{beta[0], beta[1]};
  if (b.re == 0 && b.im == 0)
    axpby_kernel<false><<<g, kThreads, 0, s>>>(m, n, a, T, b, C, ldc);
  else
    axpby_kernel<true><<<g, kThreads, 0, s>>>(m, n, a, T, b, C, ldc);
  return launched();
}
} // namespace residuum::blas
