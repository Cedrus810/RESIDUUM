#include <type_traits>
#include "product_stats.h"
#include "blas/gemm/layout.h"
#include "dispatcher/planner/contract_check.h"
#include "kernels/sm120/int8_gemm/modgemm_tma.cuh"
namespace residuum::dispatch {
namespace {
using namespace residuum::sm120;
constexpr int kTile = 64, kThreads = 256;

__host__ __device__ int64_t padded(int64_t x) { return (x + 15) / 16 * 16; } // 16-byte strides

// digits[v * kp + h] = product_digit of element h of vector v, zero padded.
// Reads run along the contiguous dimension of X, writes are 16 bytes wide.
// Both operands in one launch: the first blocks_a blocks belong to a. Block 0 also resets
// *reset, unless null.
struct DigitSide {
  int which;
  int64_t count, ld; // vectors
  const uint64_t *X;
  const VecNorm *norms;
  uint8_t *digits;
};
__global__ void digit_kernel(DigitSide a, DigitSide b, unsigned blocks_a, int64_t k, int64_t kp,
                             int bits, int window, uint32_t windows, ProductStats *reset) {
  __shared__ alignas(16) uint8_t tile[kTile][kTile];
  const int tid = threadIdx.x;
  if (reset && !blockIdx.x && !tid)
    *reset = {windows, product_shift(bits), 0, 0, UINT64_MAX, 0, 0, 0};
  const bool second = blockIdx.x >= blocks_a;
  const int which = second ? b.which : a.which;
  const int64_t count = second ? b.count : a.count, ld = second ? b.ld : a.ld;
  const uint64_t *__restrict__ X = second ? b.X : a.X;
  const VecNorm *__restrict__ norms = second ? b.norms : a.norms;
  uint8_t *__restrict__ digits = second ? b.digits : a.digits;
  const unsigned block = second ? blockIdx.x - blocks_a : blockIdx.x;
  const unsigned strips = unsigned((count + kTile - 1) / kTile);
  const int64_t v0 = int64_t(block % strips) * kTile, h0 = int64_t(block / strips) * kTile;
  for (int i = tid; i < kTile * kTile; i += kThreads) {
    const int fast = i % kTile, slow = i / kTile;
    const int v = which ? slow : fast, h = which ? fast : slow;
    uint8_t d = 0;
    if (v0 + v < count && h0 + h < k) {
      const uint64_t x = X[which ? h0 + h + (v0 + v) * ld : v0 + v + (h0 + h) * ld];
      d = window < kMaxWindows ? product_digit(x, norms[v0 + v].emax, bits, window)
                               : uint8_t((x << 1) != 0); // support
    }
    tile[v][h] = d;
  }
  __syncthreads();
  for (int i = tid; i < kTile * kTile / 16; i += kThreads) {
    const int v = i / (kTile / 16), h = i % (kTile / 16) * 16;
    if (v0 + v < count && h0 + h < kp)
      *reinterpret_cast<uint4 *>(digits + (v0 + v) * kp + h0 + h) =
          *reinterpret_cast<const uint4 *>(&tile[v][h]);
  }
}

// Merges one block of sums into the codes and reduces the block to the worst
// ratios. Divisions round up and conversions towards the safe side.
template <int kRows> struct Sink {
  const VecNorm *a, *b;
  int m, n, window;
  bool merge; // codes holds earlier windows
  uint8_t *codes; // codes[i + j * padded(m)]
  ProductStats *out;
  template <class Acc, class Row, class Col>
  __device__ __forceinline__ void operator()(const Acc &acc, const Row &row,
                                             const Col &col, int m0, int n0,
                                             uint8_t *tile) const {
    const int64_t member = blockIdx.z;
    const VecNorm *const a = this->a + member * m, *const b = this->b + member * n;
    uint8_t *const codes = this->codes + member * n * padded(m);
    constexpr int TM = sizeof(acc) / sizeof(acc[0]);
    constexpr int TN = sizeof(acc[0]) / sizeof(acc[0][0]);
    constexpr int BM = kRows, BN = tma::BN, V = BM / 16;
    constexpr int kCols = BN * V / kRows; // columns per thread below
    __syncthreads();
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
      for (int j = 0; j < TN; ++j)
#pragma unroll
        for (int c = 0; c < 4; ++c)
          tile[col(j, c) * BM + row(i, c)] =
              product_code(uint32_t(acc[i][j][c]), window);
    __syncthreads();
    // From here a thread owns 16 consecutive rows of kCols columns.
    const int tid = threadIdx.x, r0 = tid % V * 16;
    uint32_t row_min[16];
    bool row_zero[16];
#pragma unroll
    for (int i = 0; i < 16; ++i)
      row_min[i] = 256, row_zero[i] = false;
    uint32_t g_min = 256;
    float ra = 0, rb = 0;
    int need0_a = 0, need0_b = 0, zeros = 0;
    if (m0 + r0 < m)
#pragma unroll
      for (int u = 0; u < kCols; ++u) {
        const int q = tid / V + u * (kRows / V);
        if (n0 + q >= n)
          break;
        uint4 now = *reinterpret_cast<const uint4 *>(tile + q * BM + r0);
        auto *slot = reinterpret_cast<uint4 *>(codes + (n0 + q) * padded(m) + m0 + r0);
        if (merge) {
          const uint4 old = *slot;
          now = make_uint4(__vmaxu4(now.x, old.x), __vmaxu4(now.y, old.y),
                           __vmaxu4(now.z, old.z), __vmaxu4(now.w, old.w));
        }
        *slot = now;
        const VecNorm y = b[n0 + q];
        if (!y.nonzero)
          continue;
        const uint32_t word[4] = {now.x, now.y, now.z, now.w};
        uint32_t col_min = 256;
        bool col_zero = false;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
          const uint32_t c = (word[i / 4] >> (8 * (i % 4))) & 255;
          if (m0 + r0 + i >= m || !a[m0 + r0 + i].nonzero)
            continue;
          if (!c) {
            row_zero[i] = col_zero = true;
            ++zeros;
            continue;
          }
          col_min = c < col_min ? c : col_min;
          row_min[i] = c < row_min[i] ? c : row_min[i];
        }
        if (col_zero)
          need0_b = max(need0_b, y.emax + 1 - y.lsb_min);
        if (col_min < 256) {
          g_min = col_min < g_min ? col_min : g_min;
          rb = fmaxf(rb, ratio(y.l1, col_min));
        }
      }
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      if (!row_zero[i] && row_min[i] == 256)
        continue;
      const VecNorm x = a[m0 + r0 + i];
      if (row_zero[i])
        need0_a = max(need0_a, x.emax + 1 - x.lsb_min);
      if (row_min[i] < 256)
        ra = fmaxf(ra, ratio(x.l1, row_min[i]));
    }
#pragma unroll
    for (int d = 16; d; d >>= 1) {
      ra = fmaxf(ra, __shfl_down_sync(~0u, ra, d));
      rb = fmaxf(rb, __shfl_down_sync(~0u, rb, d));
      need0_a = max(need0_a, __shfl_down_sync(~0u, need0_a, d));
      need0_b = max(need0_b, __shfl_down_sync(~0u, need0_b, d));
      zeros += __shfl_down_sync(~0u, zeros, d);
      const uint32_t o = __shfl_down_sync(~0u, g_min, d);
      g_min = o < g_min ? o : g_min;
    }
    if (tid & 31)
      return;
    // Non-negative floats order like their bit patterns.
    atomicMax(reinterpret_cast<int *>(&out->ratio_a), __float_as_int(ra));
    atomicMax(reinterpret_cast<int *>(&out->ratio_b), __float_as_int(rb));
    atomicMax(&out->need0_a, need0_a);
    atomicMax(&out->need0_b, need0_b);
    if (zeros)
      atomicAdd(reinterpret_cast<unsigned long long *>(&out->zero_pairs),
                static_cast<unsigned long long>(zeros));
    if (g_min < 256)
      atomicMin(reinterpret_cast<unsigned long long *>(&out->g_min),
                static_cast<unsigned long long>(product_value(uint8_t(g_min))));
  }
  // l1 / product_value(code), rounded up. The divisor is 4, 5, 6 or 7 times a power of two;
  // each constant is at least the reciprocal, and the scaling is exact.
  __device__ __forceinline__ static float ratio(uint64_t l1, uint32_t code) {
    static_assert(0.2f * 5. >= 1 && 0.16666667f * 6. >= 1 && 0.14285715f * 7. >= 1);
    const uint32_t f = (code - 1) & 3, e = (code - 1) >> 2;
    const float inv = f < 2 ? (f ? 0.2f : 0.25f) : f == 2 ? 0.16666667f : 0.14285715f;
    return __fmul_ru(__ull2float_ru(l1), inv) * __uint_as_float((127 - e) << 23);
  }
};
template <int kRows> struct SupportSink {
  int m, n;
  uint8_t *codes;
  template <class Acc, class Row, class Col>
  __device__ __forceinline__ void operator()(const Acc &acc, const Row &row, const Col &col, int m0,
                                             int n0, uint8_t *tile) const {
    constexpr int TM = sizeof(acc) / sizeof(acc[0]);
    constexpr int TN = sizeof(acc[0]) / sizeof(acc[0][0]);
    __syncthreads();
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
      for (int j = 0; j < TN; ++j)
#pragma unroll
        for (int c = 0; c < 4; ++c)
          tile[col(j, c) * kRows + row(i, c)] = acc[i][j][c] != 0;
    __syncthreads();
    for (int e = threadIdx.x; e < kRows * tma::BN; e += kRows) {
      const int i = m0 + e % kRows, j = n0 + e / kRows;
      if (i < m && j < n && !tile[e] && !codes[i + j * padded(m)])
        codes[i + j * padded(m)] = kTrueZero;
    }
  }
};
// Digits of both operands, then their product into the sink. reset: statistics that the sink
// adds to, for the given windows; may be null.
template <int kRows, class S>
int product_in_blocks(cudaStream_t s, int ta, int tb, int64_t m, int64_t n, int64_t k, const double *A,
            int64_t lda, const double *B, int64_t ldb, const VecNorm *norm_a,
            const VecNorm *norm_b, int window, uint32_t windows, ProductStats *reset,
            void *scratch, int batch, const S &sink) {
  const int64_t kp = padded(k);
  const int bits = product_bits(k);
  auto *ga = static_cast<uint8_t *>(scratch), *gb = ga + batch * m * kp;
  // Rows of op(A) are columns of the stored matrix when A is transposed;
  // columns of op(B) are columns of the stored matrix unless B is transposed.
  const int64_t gx = (m + kRows - 1) / kRows, gy = (n + tma::BN - 1) / tma::BN;
  CUtensorMap map_a, map_b;
  if (gy > 65535 || gx * gy > INT32_MAX ||
      !tma::encode_map(&map_a, reinterpret_cast<int8_t *>(ga), batch * m, kp, kRows) ||
      !tma::encode_map(&map_b, reinterpret_cast<int8_t *>(gb), batch * n, kp, tma::BN))
    return 1;
  auto side = [&](int which, int64_t count, const double *X, int64_t ld, const VecNorm *norms,
                  uint8_t *g) {
    return DigitSide{which, count, ld, reinterpret_cast<const uint64_t *>(X), norms, g};
  };
  auto blocks = [&](int64_t count) { return (count + kTile - 1) / kTile * ((kp + kTile - 1) / kTile); };
  const int64_t na = blocks(batch * m), nb = blocks(batch * n);
  if (na + nb > INT32_MAX)
    return 1;
  digit_kernel<<<unsigned(na + nb), kThreads, 0, s>>>(
      side(ta != 0, batch * m, A, lda, norm_a, ga), side(!tb, batch * n, B, ldb, norm_b, gb),
      unsigned(na), k, kp, bits, window, windows, reset);
  if (cudaGetLastError() != cudaSuccess)
    return 2;
  auto *fn = tma::kernel<tma::kSink, S, kRows>;
  tma::Moduli moduli{};
  moduli.batch = batch; // one modulus slot, unused by the sink
  constexpr int bytes = tma::smem_bytes(kRows);
  return tma::launch_dynamic(fn, bytes, [&] {
    fn<<<dim3(unsigned(gx), unsigned(gy), unsigned(batch)), kRows, bytes, s>>>(
        moduli, map_a, map_b, int(m), int(n), int(kp), nullptr, 0, sink);
  });
}
// make(rows) = the sink for blocks of so many rows.
template <class Make>
int product(cudaStream_t s, int ta, int tb, int64_t m, int64_t n, int64_t k, const double *A,
            int64_t lda, const double *B, int64_t ldb, const VecNorm *norm_a,
            const VecNorm *norm_b, int window, uint32_t windows, ProductStats *reset,
            void *scratch, int batch, const Make &make) {
  auto go = [&](auto rows) {
    return product_in_blocks<rows()>(s, ta, tb, m, n, k, A, lda, B, ldb, norm_a, norm_b, window,
                                     windows, reset, scratch, batch, make(rows));
  };
  return tma::block_rows(m, n, batch, 1.22) == 128 ? go(std::integral_constant<int, 128>{})
                                             : go(std::integral_constant<int, tma::BM>{});
}
} // namespace

ProductCodes product_codes(int64_t m, int64_t n, int64_t k, const void *scratch) {
  return {static_cast<const uint8_t *>(scratch) + (m + n) * padded(k), padded(m)};
}

int64_t product_scratch_bytes(int64_t m, int64_t n, int64_t k, int batch) {
  int64_t bytes, codes;
  if (batch < 1 || m > INT32_MAX || n > INT32_MAX)
    return 0;
  const int64_t each = m, wide = n;
  m *= batch;
  n *= batch;
  if (m < 1 || n < 1 || k < 1 || m > INT32_MAX - tma::BM ||
      n > INT32_MAX - tma::BM - m || k > INT32_MAX - 2 * tma::BK ||
      !blas::mul_nonneg(m + n, padded(k), &bytes) ||
      !blas::mul_nonneg(padded(each) * batch, wide, &codes) || codes > INT64_MAX - bytes)
    return 0;
  return bytes + codes;
}

int scan_product_stats(cudaStream_t s, int ta, int tb, int64_t m, int64_t n,
                       int64_t k, const double *A, int64_t lda, const double *B,
                       int64_t ldb, const VecNorm *norm_a, const VecNorm *norm_b,
                       int window, uint32_t used, void *scratch,
                       ProductStats *out, int batch) {
  if (!tma::available() || !product_scratch_bytes(m, n, k, batch) || batch > 65535 || !A || !B || !norm_a || !norm_b ||
      !scratch || !out || window < 0 || window >= kMaxWindows ||
      used > kAllWindows || (used >> window & 1))
    return 1;
  auto *codes = const_cast<uint8_t *>(product_codes(batch * m, batch * n, k, scratch).codes);
  return product(s, ta, tb, m, n, k, A, lda, B, ldb, norm_a, norm_b, window, used | 1u << window,
                 out, scratch, batch,
                 [&](auto rows) {
                   return Sink<rows()>{norm_a, norm_b, int(m), int(n), window, used != 0, codes, out};
                 });
}

int scan_product_support(cudaStream_t s, int ta, int tb, int64_t m, int64_t n, int64_t k,
                         const double *A, int64_t lda, const double *B, int64_t ldb,
                         const VecNorm *norm_a, const VecNorm *norm_b, void *scratch) {
  if (!tma::available() || !product_scratch_bytes(m, n, k) || !A || !B || !norm_a || !norm_b ||
      !scratch)
    return 1;
  auto *codes = const_cast<uint8_t *>(product_codes(m, n, k, scratch).codes);
  return product(s, ta, tb, m, n, k, A, lda, B, ldb, norm_a, norm_b, kMaxWindows, 0, nullptr,
                 scratch, 1,
                 [&](auto rows) { return SupportSink<rows()>{int(m), int(n), codes}; });
}
} // namespace residuum::dispatch
