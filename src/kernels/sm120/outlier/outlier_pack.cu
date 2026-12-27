#include "outlier_pack.h"
#include "arithmetic/crt/accumulate.h"
#include "arithmetic/crt/crt_e.h"
#include "dispatcher/features/stats.h"
#include <type_traits>
namespace residuum::sm120 {
namespace {
using namespace residuum::arith;
constexpr int T = dispatch::kOutliers, W = 16;
constexpr int kPart = 3; // Mode, as in crt_pack.cu

struct Args {
  int64_t m, n, lda, ldb, ldc;
  const uint8_t *R;
  const int32_t *a, *b;
  OutlierList la, lb;
  const uint64_t *A, *B;
  uint64_t *C;
  int qa;
  Epilogue epi;
  CrtQuotient quot;
  PartialSum part;
};

// A block owns 16 x 16 elements of C, one per thread. Rows of op(B) are read along j and handed
// over through SMEM; everything else is read along i.
template <int N, int Mode>
__global__ void __launch_bounds__(W *W) pack_kernel(basis::Table t, Args p) {
  __shared__ uint64_t from_b[T][W][W + 1]; // +1: conflict-free transposed reads
  const int tid = threadIdx.x, fast = tid % W, slow = tid / W;
  const int64_t i0 = int64_t(blockIdx.x) * W, i = i0 + fast;
  int32_t k_load[T];   // outliers of row i0 + slow, to read op(B)
  uint64_t a_value[T]; // outliers of row i, 0 = unused
#pragma unroll
  for (int q = 0; q < T; ++q) {
    k_load[q] = i0 + slow < p.m ? p.la.index[(i0 + slow) * T + q] : -1;
    a_value[q] = i < p.m && p.la.index[i * T + q] >= 0 ? p.la.value[i * T + q] : 0;
  }
  for (int64_t j0 = int64_t(blockIdx.y) * W; j0 < p.n; j0 += int64_t(gridDim.y) * W) {
    if (j0 + fast < p.n)
#pragma unroll
      for (int q = 0; q < T; ++q)
        if (k_load[q] >= 0)
          from_b[q][slow][fast] = p.B[j0 + fast + int64_t(k_load[q]) * p.ldb];
    __syncthreads();
    const int64_t j = j0 + slow;
    if (i < p.m && j < p.n) {
      uint64_t x[T]; // op(A) facing the outliers of column j
      int32_t kb[T];
#pragma unroll
      for (int q = 0; q < T; ++q) {
        kb[q] = p.lb.index[j * T + q];
        x[q] = kb[q] >= 0 ? p.A[i + int64_t(kb[q]) * p.lda] : 0;
      }
      WideUint<N> z{};
      for (int l = 0; l < t.s; ++l)
        mul_add_small(z, t.weights[l], p.R[(int64_t(l) * p.n + j) * p.m + i]);
      const bool neg = center(z, t.P, p.quot);
      uint64_t dense[4]{};
#pragma unroll
      for (int w = 0; w < N; ++w)
        dense[w / 2] |= uint64_t(z.limb[w]) << (32 * (w % 2));
      Acc256 acc{};
      acc_add(acc, dense, neg);
      const int32_t ai = p.a[i], unit = ai + p.b[j];
#pragma unroll
      for (int q = 0; q < T; ++q) {
        if (a_value[q])
          acc_add_product(acc, a_value[q], from_b[q][fast][slow], unit);
        // Outlier times outlier was counted on the A side already.
        if (kb[q] >= 0 && (x[q] << 1) && top_exponent(x[q]) < ai + p.qa)
          acc_add_product(acc, x[q], p.lb.value[j * T + q], unit);
      }
      uint64_t *dst = p.C + i + j * p.ldc;
      if constexpr (Mode == kPart)
        partial_store(p.part, i + j * p.part.ld, acc_partial(acc, unit), p.epi, dst);
      else
        *dst = epilogue_apply<Mode>(p.epi, acc_pack(acc, unit), Mode == 2 ? *dst : 0);
    }
    __syncthreads();
  }
}

__global__ void transpose_kernel(int64_t rows, int64_t cols,
                                 const uint64_t *__restrict__ X, int64_t ld,
                                 uint64_t *__restrict__ Y) {
  __shared__ uint64_t tile[32][33];
  const int tx = threadIdx.x, ty = threadIdx.y;
  const int64_t r0 = int64_t(blockIdx.x) * 32;
  for (int64_t c0 = int64_t(blockIdx.y) * 32; c0 < cols; c0 += int64_t(gridDim.y) * 32) {
#pragma unroll
    for (int u = ty; u < 32; u += 8)
      if (r0 + tx < rows && c0 + u < cols)
        tile[tx][u] = X[r0 + tx + (c0 + u) * ld];
    __syncthreads();
#pragma unroll
    for (int u = ty; u < 32; u += 8)
      if (r0 + u < rows && c0 + tx < cols)
        Y[c0 + tx + (r0 + u) * cols] = tile[u][tx];
    __syncthreads();
  }
}
dim3 tiles(int64_t x, int64_t y, int w) {
  const int64_t gy = (y + w - 1) / w;
  return dim3(unsigned((x + w - 1) / w), unsigned(gy < 65535 ? gy : 65535));
}
} // namespace

int outlier_pack(cudaStream_t s, const basis::Table &t, int64_t m, int64_t n,
                 const uint8_t *R, const int32_t *a, const int32_t *b, int qa,
                 int outliers, OutlierList la, OutlierList lb, const double *A,
                 int64_t lda, const double *B, int64_t ldb, double *C,
                 int64_t ldc, const Epilogue &epi, const PartialSum *part) {
  if ((part && (!part->sum || part->ld < m)) || outliers != T || m < 1 || n < 1 || m > INT32_MAX || n > INT32_MAX ||
      lda < m || ldb < n || ldc < m || !R || !a || !b || !la.index || !la.value ||
      !lb.index || !lb.value || !A || !B || !C || epi.mode < 0 || epi.mode > 2 ||
      t.s < 2 || t.s > basis::kMaxModuli)
    return 1;
  Args p{m, n, lda, ldb, ldc, R, a, b, la, lb,
         reinterpret_cast<const uint64_t *>(A),
         reinterpret_cast<const uint64_t *>(B), reinterpret_cast<uint64_t *>(C),
         qa, epi, crt_quotient(t), part ? *part : PartialSum{}};
  auto launch = [&](auto limbs, auto mode) {
    pack_kernel<decltype(limbs)::value, decltype(mode)::value>
        <<<tiles(m, n, W), W * W, 0, s>>>(t, p);
    return cudaGetLastError() == cudaSuccess ? 0 : 2;
  };
  auto pick = [&](auto limbs) {
    return part            ? launch(limbs, std::integral_constant<int, kPart>{})
           : epi.mode == 0 ? launch(limbs, std::integral_constant<int, 0>{})
           : epi.mode == 1 ? launch(limbs, std::integral_constant<int, 1>{})
                           : launch(limbs, std::integral_constant<int, 2>{});
  };
  // q >= 53 on both sides needs more than 106 bits: 4 limbs or more.
  switch (t.crt_e_limbs) {
  case 4:
    return pick(std::integral_constant<int, 4>{});
  case 5:
    return pick(std::integral_constant<int, 5>{});
  case 6:
    return pick(std::integral_constant<int, 6>{});
  case 7:
    return pick(std::integral_constant<int, 7>{});
  default:
    return 1;
  }
}

int transpose(cudaStream_t s, int64_t rows, int64_t cols, const double *X,
              int64_t ld, double *Y) {
  if (rows < 1 || cols < 1 || rows > INT32_MAX || cols > INT32_MAX ||
      ld < rows || !X || !Y)
    return 1;
  transpose_kernel<<<tiles(rows, cols, 32), dim3(32, 8), 0, s>>>(
      rows, cols, reinterpret_cast<const uint64_t *>(X), ld,
      reinterpret_cast<uint64_t *>(Y));
  return cudaGetLastError() == cudaSuccess ? 0 : 2;
}
} // namespace residuum::sm120
