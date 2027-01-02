#pragma once
// FP32 C = A B from six INT8 products of three slices each, in one kernel
// (docs/plans/2026-12-28-fp32-d3-design.md). With P0 = A0 B0, P1 = A0 B1 + A1 B0 and
// P2 = A0 B2 + A1 B1 + A2 B0, exact in INT32,
//   C_ij = RN32(P0 2^16 + P1 2^8 + P2) 2^(ea_i + eb_j - 16).
// The three sums stay in registers (192 of them), so nothing but C is written. TMA and mma as in
// int8_gemm/modgemm_tma.cuh, with tiles of 64 terms: all six slices of a tile and those of the
// next one just fit into the 99 KiB of shared memory.
#include "kernels/sm120/fp32/pack.cuh"
#include "kernels/sm120/int8_gemm/modgemm_tma.cuh"
namespace residuum::sm120::fp32 {
constexpr int BM = 128, BN = 128, BK = 64, Stages = 2;
constexpr int SA = BM * BK, SB = BN * BK, kStage = 3 * (SA + SB);
constexpr int kSmem = Stages * kStage + Stages * 8;
static_assert(kSmem <= 101376 && Stages * kStage >= (BM * BN + BM + BN) * 4); // reused by the epilogue
// |P2| <= 3 * 2^14 K: from K = 43691 on it may leave INT32. A multiple of the tile below that;
// longer products go in segments whose integers are added in INT64.
constexpr int kMostK = 43648;
static_assert(kMostK % BK == 0 && 3ll * (1 << 14) * kMostK < (1ll << 31));
constexpr int kGroupM = 4; // blocks of one M group share B tiles in L2, as in modgemm_tma.cuh

struct Target {
  float *C; // row-major m x n
  int64_t ldc;
  const int32_t *ea, *eb;
  int64_t *sum;     // m x n, only for several segments
  bool first, last; // segment
};

// Internal linkage, like gemm() below: the stubs of a template that two source files launch are
// merged by the linker, and the kernel is then not found (cudaFuncSetAttribute fails).
template <bool kSegments>
static __global__ __launch_bounds__(kThreads)
void gemm_kernel(const __grid_constant__ CUtensorMap map_a, const __grid_constant__ CUtensorMap map_b,
                 int m, int n, int k, Target to) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 1200
  constexpr int WN = 2, TM = 2, TN = 8; // 8 warps of 32 x 64
  const int gm = gridDim.x, gn = gridDim.y, lin = blockIdx.x + blockIdx.y * gm;
  const int group = lin / (kGroupM * gn), rem = lin % (kGroupM * gn), width = min(gm - group * kGroupM, kGroupM);
  const int m0 = (group * kGroupM + rem % width) * BM, n0 = rem / width * BN;

  extern __shared__ __align__(1024) int8_t smem[];
  auto *const bar = reinterpret_cast<uint64_t *>(smem + Stages * kStage);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wm = warp / WN, wn = warp % WN;
  if (tid == 0) {
    for (int i = 0; i < Stages; ++i)
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" : : "r"(tma::smem_addr(bar + i)));
    asm volatile("fence.mbarrier_init.release.cluster;");
  }
  __syncthreads();

  auto copy = [&](int8_t *dst, const CUtensorMap &map, int h, int v, int st) { // slices 0, 1, 2 in a row
    asm volatile("cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes "
                 "[%0], [%1, {%2, %3, %4}], [%5];"
                 : : "r"(tma::smem_addr(dst)), "l"(&map), "r"(h), "r"(v), "r"(0), "r"(tma::smem_addr(bar + st))
                 : "memory");
  };
  auto issue = [&](int st, int kt) {
    if (tid)
      return;
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                 : : "r"(tma::smem_addr(bar + st)), "r"(kStage) : "memory");
    copy(smem + st * kStage, map_a, kt * BK, m0, st);
    copy(smem + st * kStage + 3 * SA, map_b, kt * BK, n0, st);
  };
  auto wait = [&](int st, int phase) {
    int ok;
    do
      asm volatile("{ .reg .pred P; mbarrier.try_wait.parity.shared::cta.b64 P, [%1], %2; selp.b32 %0, 1, 0, P; }"
                   : "=r"(ok) : "r"(tma::smem_addr(bar + st)), "r"(phase) : "memory");
    while (!ok);
  };

  // The TMA 64-byte swizzle exchanges the 16-byte pieces of row r by (r >> 1) & 3: the eight rows of
  // one ldmatrix block are in eight different bank groups. Term 32 h + c is at the offset for h = 0
  // with bit 5 flipped.
  auto offset = [](int r, int c) { return r * BK + (c ^ (r >> 1 & 3) << 4); };
  const int oa = offset(wm * TM * 16 + (lane & 15), (lane >> 4) * 16);
  const int ob = offset(wn * TN * 8 + (lane >> 4) * 8 + (lane & 7), (lane >> 3 & 1) * 16);

  int32_t acc[3][TM][TN][4];
#pragma unroll
  for (int l = 0; l < 3; ++l)
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
      for (int j = 0; j < TN; ++j)
#pragma unroll
        for (int c = 0; c < 4; ++c)
          acc[l][i][j][c] = 0;
  auto load_a = [&](const int8_t *tile, int slice, uint32_t (&a)[TM][4]) {
#pragma unroll
    for (int i = 0; i < TM; ++i)
      tma::ldmatrix(a[i], tile + slice * SA + i * 16 * BK);
  };
  auto load_b = [&](const int8_t *tile, int slice, uint32_t (&b)[TN][2]) {
#pragma unroll
    for (int j = 0; j < TN / 2; ++j) {
      uint32_t r[4];
      tma::ldmatrix(r, tile + 3 * SA + slice * SB + j * 16 * BK);
      b[2 * j][0] = r[0], b[2 * j][1] = r[1], b[2 * j + 1][0] = r[2], b[2 * j + 1][1] = r[3];
    }
  };
  auto multiply = [&](int32_t (&to)[TM][TN][4], const uint32_t (&a)[TM][4], const uint32_t (&b)[TN][2]) {
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
      for (int jj = 0; jj < TN; ++jj) {
        const int j = i & 1 ? TN - 1 - jj : jj;
        tma::mma(to[i][j], a[i], b[j]);
      }
  };

  const int tiles = (k + BK - 1) / BK;
  issue(0, 0);
  int stage = 0, phase = 0;
  for (int kt = 0; kt < tiles; ++kt) {
    // Everybody is done with the other stage since the __syncthreads below.
    if (kt + 1 < tiles)
      issue(stage ^ 1, kt + 1);
    wait(stage, phase);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int8_t *const ta = smem + stage * kStage + (oa ^ h * 32), *const tb = smem + stage * kStage + (ob ^ h * 32);
      // The sums leave room for few fragments. In this order each slice is loaded once, and no more
      // than two of A and one of B are alive. (ptxas merges a second load of the same slice with the
      // first, so loading again saves no registers.)
      uint32_t a0[TM][4], a1[TM][4], a2[TM][4], b0[TN][2], b1[TN][2], b2[TN][2];
      load_a(ta, 2, a2), load_b(tb, 0, b0), multiply(acc[2], a2, b0);
      load_a(ta, 1, a1), multiply(acc[1], a1, b0);
      load_a(ta, 0, a0), multiply(acc[0], a0, b0);
      load_b(tb, 1, b1), multiply(acc[2], a1, b1);
      multiply(acc[1], a0, b1);
      load_b(tb, 2, b2), multiply(acc[2], a0, b2);
    }
    __syncthreads();
    phase ^= stage;
    stage ^= 1;
  }

  // acc[l][i][j][c] belongs to element (row, col) of the block.
  auto row = [&](int i, int c) { return wm * TM * 16 + i * 16 + (lane >> 2) + (c >> 1) * 8; };
  auto col = [&](int j, int c) { return wn * TN * 8 + j * 8 + 2 * (lane & 3) + (c & 1); };
  auto integer = [&](int i, int j, int c) {
    return (int64_t(acc[0][i][j][c]) << 16) + (int64_t(acc[1][i][j][c]) << 8) + acc[2][i][j][c];
  };
  if constexpr (kSegments) {
    // The integers of the block are too many for shared memory, half of its rows (one i) are not.
    // First out of the registers, then the additions.
    static_assert(Stages * kStage >= BM / 2 * BN * 8);
    auto *const s_z = reinterpret_cast<int64_t *>(smem);
#pragma unroll
    for (int i = 0; i < TM; ++i) {
      auto place = [](int r, int c) { return r * BN + (c + r * 8 & BN - 1); };
#pragma unroll
      for (int j = 0; j < TN; ++j)
#pragma unroll
        for (int c = 0; c < 4; ++c)
          s_z[place(row(0, c) - wm * 16, col(j, c))] = integer(i, j, c);
      __syncthreads();
      for (int v = tid; v < BM / 2 * BN; v += kThreads) {
        const int half = v / BN, r = m0 + half + (half / 16 + i) * 16, q = n0 + v % BN;
        if (r >= m || q >= n)
          continue;
        int64_t z = s_z[place(half, v % BN)], *const at = to.sum + int64_t(r) * n + q;
        if (!to.first)
          z += *at;
        if (to.last)
          to.C[r * to.ldc + q] = ldexpf(float(z), to.ea[r] + to.eb[q] - 16);
        else
          *at = z;
      }
      __syncthreads();
    }
    return;
  }
  // In two steps, because the sums leave no registers for more than their conversion: the rounded
  // integers go to shared memory (everybody is done with the slices), then they are scaled and
  // stored by rows. Each row is turned by 8 elements against the one before, so that the 32 pairs of
  // a warp cover the banks evenly.
  auto *const s_c = reinterpret_cast<float *>(smem);
  auto *const s_e = reinterpret_cast<int32_t *>(smem + BM * BN * 4); // ea, then eb - 16
  auto place = [](int r, int c) { return r * BN + (c + r * 8 & BN - 1); };
#pragma unroll
  for (int i = 0; i < TM; ++i)
#pragma unroll
    for (int j = 0; j < TN; ++j)
#pragma unroll
      for (int c = 0; c < 4; c += 2)
        *reinterpret_cast<float2 *>(s_c + place(row(i, c), col(j, c))) =
            make_float2(float(integer(i, j, c)), float(integer(i, j, c + 1)));
  if (tid < BM)
    s_e[tid] = m0 + tid < m ? to.ea[m0 + tid] : 0;
  else
    s_e[tid] = n0 + tid - BM < n ? to.eb[n0 + tid - BM] - 16 : 0;
  __syncthreads();
  const bool whole = m0 + BM <= m && n0 + BN <= n && ((reinterpret_cast<uintptr_t>(to.C) | uint64_t(to.ldc) * 4) & 15) == 0;
  for (int v = tid; v < BM * BN / 4; v += kThreads) {
    const int r = v / (BN / 4), q = v % (BN / 4) * 4, ea = s_e[r];
    if (m0 + r >= m)
      break;
    float4 x = *reinterpret_cast<const float4 *>(s_c + place(r, q));
    const int4 eb = *reinterpret_cast<const int4 *>(s_e + BM + q);
    // With exponents in [-60, 60] neither product with an integer below 2^63 is subnormal, and Inf
    // comes out where ldexpf() gives it.
    auto usual = [](int e) { return unsigned(e + 60) <= 120u; };
    auto power = [](int e) { return __uint_as_float(uint32_t(e + 127) << 23); };
    if (usual(ea) && usual(eb.x) && usual(eb.y) && usual(eb.z) && usual(eb.w)) {
      const float f = power(ea);
      x = make_float4(x.x * f * power(eb.x), x.y * f * power(eb.y), x.z * f * power(eb.z), x.w * f * power(eb.w));
    } else {
      x = make_float4(ldexpf(x.x, ea + eb.x), ldexpf(x.y, ea + eb.y), ldexpf(x.z, ea + eb.z), ldexpf(x.w, ea + eb.w));
    }
    float *const at = to.C + (m0 + r) * to.ldc + n0 + q;
    if (whole) {
      *reinterpret_cast<float4 *>(at) = x;
    } else {
      const float y[4] = {x.x, x.y, x.z, x.w};
#pragma unroll
      for (int c = 0; c < 4; ++c)
        if (n0 + q + c < n)
          at[c] = y[c];
    }
  }
#endif
}

// k terms from the first on; the three slices are the third dimension.
inline bool encode_map(CUtensorMap *map, const Sliced &x, int first, int k) {
  using Fn = CUresult(CUDAAPI *)(CUtensorMap *, CUtensorMapDataType, cuuint32_t, void *, const cuuint64_t *,
                                 const cuuint64_t *, const cuuint32_t *, const cuuint32_t *, CUtensorMapInterleave,
                                 CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
  static const Fn encode = [] {
    void *f = nullptr;
    cudaDriverEntryPointQueryResult found;
    if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &f, 12000, cudaEnableDefault, &found) ||
        found != cudaDriverEntryPointSuccess)
      f = nullptr;
    return reinterpret_cast<Fn>(f);
  }();
  const cuuint64_t dim[3] = {cuuint64_t(k), cuuint64_t(x.count), 3};
  const cuuint64_t stride[2] = {cuuint64_t(x.pitch), cuuint64_t(x.plane())};
  const cuuint32_t box[3] = {BK, BM, 3}, step[3] = {1, 1, 1};
  static_assert(BM == BN);
  return encode && encode(map, CU_TENSOR_MAP_DATA_TYPE_UINT8, 3, x.planes + first, dim, stride, box, step,
                          CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B,
                          CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

// Shapes for which the whole call, with the wait for accurate() and B sliced beforehand, beat native
// SGEMM on an RTX 5090: 1.1 to 2.3 times as fast on the 34 measured ones that this accepts, 0.4 to
// 1.05 times on the 8 that it refuses (experiments/2026-12-29_fp32_d3). With B sliced in the call the
// smallest ones only break even. Below 128 blocks of C not every SM has work.
inline bool faster(int m, int n, int k) {
  return m >= 512 && n >= 512 && k >= 512 && int64_t(m) * n >= int64_t(1) << 21;
}
// Device bytes of `sum` below.
inline size_t sum_bytes(int m, int n, int k) { return k > kMostK ? size_t(m) * size_t(n) * 8 : 0; }
// C = A B, row-major, for a = the rows of A and b = the columns of B. Returns 0, 1 for a bad
// argument, 2 for a failed launch, 3 if this GPU has other kernels.
static inline int gemm(cudaStream_t s, const Sliced &a, const Sliced &b, float *C, int64_t ldc, int64_t *sum = nullptr) {
  const int m = a.count, n = b.count, k = a.k;
  if (m < 1 || n < 1 || k < 1 || b.k != k || !C || ldc < n || (k > kMostK && !sum) || a.pitch % 16 || b.pitch % 16 ||
      (reinterpret_cast<uintptr_t>(a.planes) | reinterpret_cast<uintptr_t>(b.planes)) % 16)
    return 1;
  int device = 0, major = 0;
  if (cudaGetDevice(&device) || cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device))
    return 2;
  if (major < 12)
    return 3;
  cudaGetLastError(); // as in pack()
  const dim3 grid(unsigned(m + BM - 1) / BM, unsigned(n + BN - 1) / BN);
  for (int first = 0; first < k; first += kMostK) {
    const int part = k - first < kMostK ? k - first : kMostK;
    CUtensorMap map_a, map_b;
    if (!encode_map(&map_a, a, first, part) || !encode_map(&map_b, b, first, part))
      return 2;
    const Target to{C, ldc, a.exp, b.exp, sum, first == 0, first + part == k};
    const int rc =
        k > kMostK
            ? tma::launch_dynamic(gemm_kernel<true>, kSmem,
                                  [&] { gemm_kernel<true><<<grid, kThreads, kSmem, s>>>(map_a, map_b, m, n, part, to); })
            : tma::launch_dynamic(gemm_kernel<false>, kSmem, [&] {
                gemm_kernel<false><<<grid, kThreads, kSmem, s>>>(map_a, map_b, m, n, part, to);
              });
    if (rc)
      return rc;
  }
  return 0;
}
} // namespace residuum::sm120::fp32
