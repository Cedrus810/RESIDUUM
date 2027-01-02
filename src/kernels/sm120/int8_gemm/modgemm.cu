#include "modgemm.h"
#include "arithmetic/rns/residue.h"
#include "modgemm_tma.cuh"
#include <cute/tensor.hpp>

namespace residuum::sm120 {
namespace {

using namespace cute;
using namespace residuum::arith;

// 16-byte XOR swizzle for K-major SMEM tiles of width BK = 64 bytes:
// row r in [0..BM-1], col c in [0..63] -> offset = r*64 + (c ^ ((r>>1 & 3) << 4))
// (the TMA 64-byte swizzle). The 8 rows of one ldmatrix.m8n8 block use 8
// different 16-byte bank groups; with r & 3 rows r and r + 4 would collide.
__device__ __forceinline__ int swizzle64(int r, int c) {
  return r * 64 + (c ^ (((r >> 1) & 3) << 4));
}

// Load a BM x 64 tile of column-major A (M x K, stride (1, M)) into swizzled
// K-major SMEM sA (BM x 64).
// Fast path: 4x4 byte transpose in registers -> coalesced 32-bit global loads
// and coalesced 32-bit SMEM stores. Tail path: predicated byte loads + zero fill.
template <int BM, int Threads>
__device__ __forceinline__ void
load_tile_a(const int8_t *__restrict__ Ap, int8_t *__restrict__ sA, int64_t m,
            int64_t k, int64_t m0, int64_t k0, bool full_tile) {
  int tid = threadIdx.x;
  constexpr int kCols = 64;
  if (full_tile && ((m0 & 3) == 0) && ((m & 3) == 0) &&
      ((reinterpret_cast<uintptr_t>(Ap) & 3) == 0)) {
    // Each 4x4 block covers 4 rows x 4 cols (16 bytes).
    // Total 4x4 blocks = (BM/4) * (64/4) = BM * 4.
    constexpr int blocks_m = BM / 4;
    constexpr int blocks_k = kCols / 4;
    constexpr int total_blocks = blocks_m * blocks_k;
    for (int idx = tid; idx < total_blocks; idx += Threads) {
      int bm = idx % blocks_m; // contiguous along M for coalescing
      int bk = idx / blocks_m;
      int rm = bm * 4;
      int ck = bk * 4;
      const int8_t *base = Ap + (m0 + rm) + (k0 + ck) * m;
      uint32_t c0 = *reinterpret_cast<const uint32_t *>(base + 0 * m);
      uint32_t c1 = *reinterpret_cast<const uint32_t *>(base + 1 * m);
      uint32_t c2 = *reinterpret_cast<const uint32_t *>(base + 2 * m);
      uint32_t c3 = *reinterpret_cast<const uint32_t *>(base + 3 * m);
      // 4x4 byte transpose via __byte_perm:
      uint32_t t0 = __byte_perm(c0, c1, 0x5140); // [a00, a01, a10, a11]
      uint32_t t1 = __byte_perm(c2, c3, 0x5140); // [a02, a03, a12, a13]
      uint32_t t2 = __byte_perm(c0, c1, 0x7362); // [a20, a21, a30, a31]
      uint32_t t3 = __byte_perm(c2, c3, 0x7362); // [a22, a23, a32, a33]
      uint32_t r0 = __byte_perm(t0, t1, 0x5410);
      uint32_t r1 = __byte_perm(t0, t1, 0x7632);
      uint32_t r2 = __byte_perm(t2, t3, 0x5410);
      uint32_t r3 = __byte_perm(t2, t3, 0x7632);
      *reinterpret_cast<uint32_t *>(sA + swizzle64(rm + 0, ck)) = r0;
      *reinterpret_cast<uint32_t *>(sA + swizzle64(rm + 1, ck)) = r1;
      *reinterpret_cast<uint32_t *>(sA + swizzle64(rm + 2, ck)) = r2;
      *reinterpret_cast<uint32_t *>(sA + swizzle64(rm + 3, ck)) = r3;
    }
  } else {
    constexpr int total = BM * kCols;
    for (int idx = tid; idx < total; idx += Threads) {
      int rm = idx % BM;
      int ck = idx / BM;
      int64_t gm = m0 + rm;
      int64_t gk = k0 + ck;
      int8_t val = (gm < m && gk < k) ? Ap[gm + gk * m] : int8_t(0);
      sA[swizzle64(rm, ck)] = val;
    }
  }
}

// Load a BN x 64 tile of column-major B (K x N, stride (1, K), i.e. N x K
// K-major) into swizzled K-major SMEM sB (BN x 64).
// Fast path: 16-byte (uint4) vectorized loads along K!
template <int BN, int Threads>
__device__ __forceinline__ void
load_tile_b(const int8_t *__restrict__ Bp, int8_t *__restrict__ sB, int64_t k,
            int64_t n, int64_t n0, int64_t k0, bool full_tile) {
  int tid = threadIdx.x;
  constexpr int kCols = 64;
  if (full_tile && ((k0 & 15) == 0) && ((k & 15) == 0) &&
      ((reinterpret_cast<uintptr_t>(Bp) & 15) == 0)) {
    constexpr int vecs_k = kCols / 16; // 4
    constexpr int total_vecs = BN * vecs_k;
    for (int idx = tid; idx < total_vecs; idx += Threads) {
      int rn = idx / vecs_k;
      int ck = (idx % vecs_k) * 16;
      uint4 v = *reinterpret_cast<const uint4 *>(Bp + (k0 + ck) + (n0 + rn) * k);
      *reinterpret_cast<uint4 *>(sB + swizzle64(rn, ck)) = v;
    }
  } else {
    constexpr int total = BN * kCols;
    for (int idx = tid; idx < total; idx += Threads) {
      int ck = idx % kCols;
      int rn = idx / kCols;
      int64_t gn = n0 + rn;
      int64_t gk = k0 + ck;
      int8_t val = (gn < n && gk < k) ? Bp[gk + gn * k] : int8_t(0);
      sB[swizzle64(rn, ck)] = val;
    }
  }
}

template <int BM, int BN, int WarpM, int WarpN, bool Reduce>
__global__ void __launch_bounds__(WarpM * WarpN * 32)
modgemm_kernel(uint32_t p, int64_t m, int64_t n, int64_t k, int chunk_tiles,
               const int8_t *__restrict__ Ap, const int8_t *__restrict__ Bp,
               uint8_t *__restrict__ Rp, int64_t ldr) {
  constexpr int BK = 64;
  constexpr int Threads = WarpM * WarpN * 32;

  int64_t m0 = int64_t(blockIdx.x) * BM;
  int64_t n0 = int64_t(blockIdx.y) * BN;

  // Double-buffered SMEM (2 stages)
  __shared__ alignas(16) int8_t smem_a[2][BM * BK];
  __shared__ alignas(16) int8_t smem_b[2][BN * BK];

  // CuTe TiledMMA using non-saturating SM80_16x8x32_S32S8S8S32_TN
  using MmaAtom = MMA_Atom<SM80_16x8x32_S32S8S8S32_TN>;
  using TiledMma = TiledMMA<MmaAtom, Layout<Shape<Int<WarpM>, Int<WarpN>, _1>>>;
  TiledMma tiled_mma;
  auto thr_mma = tiled_mma.get_slice(threadIdx.x);

  // Build swizzled SMEM tensor layouts matching swizzle64
  // Swizzle<2, 4, 3>: 2 bits at bit 4 (16B), shifted from bit 7 (row bits 1..2)
  auto sA_layout = composition(Swizzle<2, 4, 3>{},
                               Layout<Shape<Int<BM>, Int<BK>>, Stride<Int<BK>, _1>>{});
  auto sB_layout = composition(Swizzle<2, 4, 3>{},
                               Layout<Shape<Int<BN>, Int<BK>>, Stride<Int<BK>, _1>>{});

  auto sA0 = make_tensor(make_smem_ptr(smem_a[0]), sA_layout);
  auto sA1 = make_tensor(make_smem_ptr(smem_a[1]), sA_layout);
  auto sB0 = make_tensor(make_smem_ptr(smem_b[0]), sB_layout);
  auto sB1 = make_tensor(make_smem_ptr(smem_b[1]), sB_layout);

  // Register fragments for A, B, INT32 accumulator, and canonical uint32 residue
  auto tCrA = thr_mma.partition_fragment_A(sA0);
  auto tCrB = thr_mma.partition_fragment_B(sB0);
  auto acc = partition_fragment_C(tiled_mma, Shape<Int<BM>, Int<BN>>{});
  auto res = make_tensor_like<uint32_t>(acc);
  clear(acc);
  clear(res);

  // ldmatrix copies from swizzled SMEM to MMA register fragments
  auto s2r_copy_a = make_tiled_copy_A(Copy_Atom<SM75_U32x4_LDSM_N, int8_t>{}, tiled_mma);
  auto s2r_copy_b = make_tiled_copy_B(Copy_Atom<SM75_U32x2_LDSM_N, int8_t>{}, tiled_mma);
  auto s2r_thr_a = s2r_copy_a.get_slice(threadIdx.x);
  auto s2r_thr_b = s2r_copy_b.get_slice(threadIdx.x);

  auto tXsA0 = s2r_thr_a.partition_S(sA0);
  auto tXsA1 = s2r_thr_a.partition_S(sA1);
  auto tXrA = s2r_thr_a.retile_D(tCrA);

  auto tXsB0 = s2r_thr_b.partition_S(sB0);
  auto tXsB1 = s2r_thr_b.partition_S(sB1);
  auto tXrB = s2r_thr_b.retile_D(tCrB);

  int64_t num_k_tiles = (k + BK - 1) / BK;
  bool full_m = (m0 + BM <= m);
  bool full_n = (n0 + BN <= n);

  // Prologue: load tile 0 into stage 0
  if (num_k_tiles > 0) {
    bool full_k0 = (BK <= k);
    load_tile_a<BM, Threads>(Ap, smem_a[0], m, k, m0, 0, full_m && full_k0);
    load_tile_b<BN, Threads>(Bp, smem_b[0], k, n, n0, 0, full_n && full_k0);
  }
  __syncthreads();

  int tiles_in_chunk = 0;
  for (int64_t kt = 0; kt < num_k_tiles; ++kt) {
    int stage = int(kt & 1);
    int next_stage = stage ^ 1;

    // Issue next tile load into next_stage while computing current stage?
    // Since load_tile_a/b use registers+SMEM directly, run MMA on current stage
    // first, then load next_stage after __syncthreads() to avoid SMEM hazard
    // when Threads overlap; wait: stages are disjoint buffers, so we can load
    // next_stage BEFORE __syncthreads()!
    if (kt + 1 < num_k_tiles) {
      int64_t k_next = (kt + 1) * BK;
      bool full_kn = (k_next + BK <= k);
      load_tile_a<BM, Threads>(Ap, smem_a[next_stage], m, k, m0, k_next,
                               full_m && full_kn);
      load_tile_b<BN, Threads>(Bp, smem_b[next_stage], k, n, n0, k_next,
                               full_n && full_kn);
    }

    // Compute MMA on current stage (BK = 64 -> 2 K-blocks of 32)
    auto const &tXsA = (stage == 0) ? tXsA0 : tXsA1;
    auto const &tXsB = (stage == 0) ? tXsB0 : tXsB1;
#pragma unroll
    for (int kk = 0; kk < size<2>(tCrA); ++kk) {
      copy(s2r_copy_a, tXsA(_, _, kk), tXrA(_, _, kk));
      copy(s2r_copy_b, tXsB(_, _, kk), tXrB(_, _, kk));
      gemm(tiled_mma, tCrA(_, _, kk), tCrB(_, _, kk), acc);
    }

    if constexpr (Reduce) {
      ++tiles_in_chunk;
      if (tiles_in_chunk == chunk_tiles || kt + 1 == num_k_tiles) {
#pragma unroll
        for (int i = 0; i < size(acc); ++i) {
          res(i) = addmod(res(i), reduce_acc(acc(i), p), p);
          acc(i) = 0;
        }
        tiles_in_chunk = 0;
      }
    }

    __syncthreads();
  }

  // Epilogue: write canonical uint8 residue to Rp (column-major, ld = ldr)
  auto c_coord = make_identity_tensor(Shape<Int<BM>, Int<BN>>{});
  auto tCcC = thr_mma.partition_C(c_coord);
#pragma unroll
  for (int i = 0; i < size(acc); ++i) {
    int64_t gm = m0 + int64_t(get<0>(tCcC(i)));
    int64_t gn = n0 + int64_t(get<1>(tCcC(i)));
    if (gm < m && gn < n) {
      if constexpr (Reduce)
        Rp[gm + gn * ldr] = static_cast<uint8_t>(res(i));
      else
        Rp[gm + gn * ldr] = static_cast<uint8_t>(acc(i) & 0xff);
    }
  }
}

// 16-byte XOR swizzle for M-major SMEM sA_col (64 x 128):
// k in [0..63], m in [0..127] -> k*128 + (m ^ ((k & 7) << 4))
__device__ __forceinline__ int swizzle_acol128(int k, int m) {
  return k * 128 + (m ^ ((k & 7) << 4));
}

__device__ __forceinline__ void cp_async16(void *smem_dst, const void *gmem_src) {
  uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_addr),
               "l"(gmem_src));
}

__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::);
}

template <int N> __device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

__device__ __forceinline__ uint32_t pack4_i8(int8_t b0, int8_t b1, int8_t b2,
                                             int8_t b3) {
  return uint32_t(uint8_t(b0)) | (uint32_t(uint8_t(b1)) << 8) |
         (uint32_t(uint8_t(b2)) << 16) | (uint32_t(uint8_t(b3)) << 24);
}

// High-throughput 128x128x64, 3-stage cp.async, 256 threads (2x4 warps, 64x32/warp),
// L2 CTA swizzle (group 8), SingleChunk specialization (no res[] registers when k <= chunk).
template <bool Reduce, bool SingleChunk>
__global__ void __launch_bounds__(256, 2)
modgemm_128x128_kernel(uint32_t p, int64_t m, int64_t n, int64_t k,
                       int chunk_tiles, const int8_t *__restrict__ Ap,
                       const int8_t *__restrict__ Bp, uint8_t *__restrict__ Rp,
                       int64_t ldr) {
  constexpr int BM = 128, BN = 128, BK = 64, Stages = 3;
  constexpr int Threads = 256;

  // L2 CTA swizzle along M in groups of 8
  int grid_m = int((m + BM - 1) / BM);
  int grid_n = int((n + BN - 1) / BN);
  int linear = blockIdx.x + blockIdx.y * gridDim.x;
  constexpr int kGroupM = 8;
  int group_size = kGroupM * grid_n;
  int group_id = linear / group_size;
  int first_m = group_id * kGroupM;
  int gm_size = min(grid_m - first_m, kGroupM);
  int rem = linear % group_size;
  int bm = first_m + (rem % gm_size);
  int bn = rem / gm_size;
  if (bm >= grid_m || bn >= grid_n)
    return;

  int64_t m0 = int64_t(bm) * BM;
  int64_t n0 = int64_t(bn) * BN;

  __shared__ alignas(16) int8_t sA[Stages][BK * BM]; // 3 x 8 KiB = 24 KiB
  __shared__ alignas(16) int8_t sB[Stages][BN * BK]; // 3 x 8 KiB = 24 KiB

  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int warp_m = warp >> 2; // 0..1 (64 rows each = 4 x 16)
  int warp_n = warp & 3;  // 0..3 (32 cols each = 4 x 8)
  int group_id_lane = lane >> 2; // 0..7
  int tid_in_grp = lane & 3;     // 0..3

  bool aligned_a = ((m & 15) == 0) && ((m0 + BM) <= m) &&
                   ((reinterpret_cast<uintptr_t>(Ap) & 15) == 0);
  bool aligned_b = ((k & 15) == 0) && ((n0 + BN) <= n) &&
                   ((reinterpret_cast<uintptr_t>(Bp) & 15) == 0);

  auto issue_stage = [&](int stage, int64_t k0) {
    bool full_k = (k0 + BK <= k);
    // Load A (64 x 128 M-major): 512 uint4s / 256 threads = 2 per thread
    if (aligned_a && full_k) {
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        int idx = tid + it * Threads;
        int rm = (idx & 7) * 16;
        int ck = idx >> 3;
        cp_async16(&sA[stage][swizzle_acol128(ck, rm)],
                   Ap + (m0 + rm) + (k0 + ck) * m);
      }
    } else {
      for (int idx = tid; idx < BK * BM; idx += Threads) {
        int rm = idx & 127;
        int ck = idx >> 7;
        int64_t gm = m0 + rm, gk = k0 + ck;
        sA[stage][swizzle_acol128(ck, rm)] =
            (gm < m && gk < k) ? Ap[gm + gk * m] : int8_t(0);
      }
    }
    // Load B (128 x 64 K-major): 512 uint4s / 256 threads = 2 per thread
    if (aligned_b && full_k) {
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        int idx = tid + it * Threads;
        int ck = (idx & 3) * 16;
        int rn = idx >> 2;
        cp_async16(&sB[stage][swizzle64(rn, ck)],
                   Bp + (k0 + ck) + (n0 + rn) * k);
      }
    } else {
      for (int idx = tid; idx < BN * BK; idx += Threads) {
        int ck = idx & 63;
        int rn = idx >> 6;
        int64_t gn = n0 + rn, gk = k0 + ck;
        sB[stage][swizzle64(rn, ck)] =
            (gn < n && gk < k) ? Bp[gk + gn * k] : int8_t(0);
      }
    }
    cp_async_commit();
  };

  int64_t num_k_tiles = (k + BK - 1) / BK;

  // Prologue: prefetch up to Stages-1 tiles
  int prefetch = int(min<int64_t>(num_k_tiles, Stages - 1));
  for (int s = 0; s < prefetch; ++s)
    issue_stage(s, int64_t(s) * BK);

  // Accumulators: 4 M-atoms x 4 N-atoms x 4 int32s = 64 registers/thread
  int32_t acc[4][4][4];
#pragma unroll
  for (int mi = 0; mi < 4; ++mi)
#pragma unroll
    for (int ni = 0; ni < 4; ++ni)
#pragma unroll
      for (int c = 0; c < 4; ++c)
        acc[mi][ni][c] = 0;

  // Canonical residue accumulators (only materialized if Reduce && !SingleChunk)
  uint32_t res[(Reduce && !SingleChunk) ? 4 : 1][(Reduce && !SingleChunk) ? 4 : 1][4];
  if constexpr (Reduce && !SingleChunk) {
#pragma unroll
    for (int mi = 0; mi < 4; ++mi)
#pragma unroll
      for (int ni = 0; ni < 4; ++ni)
#pragma unroll
        for (int c = 0; c < 4; ++c)
          res[mi][ni][c] = 0;
  }

  int tiles_in_chunk = 0;
  for (int64_t kt = 0; kt < num_k_tiles; ++kt) {
    // Issue tile kt + (Stages - 1) if available
    int64_t k_load = kt + (Stages - 1);
    if (k_load < num_k_tiles)
      issue_stage(int(k_load % Stages), k_load * BK);

    // Wait for current stage to finish async copy
    if (k_load < num_k_tiles)
      cp_async_wait<Stages - 1>();
    else
      cp_async_wait<0>();
    __syncthreads();

    int stage = int(kt % Stages);
    const int8_t *curA = sA[stage];
    const int8_t *curB = sB[stage];

    // Two K-steps of 32 (kk = 0, 32)
#pragma unroll
    for (int kk = 0; kk < 64; kk += 32) {
      // Load 4 A-fragments (each 16x32 -> 4 uint32s)
      uint32_t ra[4][4];
      int k_lo = kk + tid_in_grp * 4;
      int k_hi = k_lo + 16;
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        int r0 = warp_m * 64 + mi * 16 + group_id_lane;
        int r1 = r0 + 8;
        ra[mi][0] = pack4_i8(curA[swizzle_acol128(k_lo + 0, r0)],
                             curA[swizzle_acol128(k_lo + 1, r0)],
                             curA[swizzle_acol128(k_lo + 2, r0)],
                             curA[swizzle_acol128(k_lo + 3, r0)]);
        ra[mi][1] = pack4_i8(curA[swizzle_acol128(k_lo + 0, r1)],
                             curA[swizzle_acol128(k_lo + 1, r1)],
                             curA[swizzle_acol128(k_lo + 2, r1)],
                             curA[swizzle_acol128(k_lo + 3, r1)]);
        ra[mi][2] = pack4_i8(curA[swizzle_acol128(k_hi + 0, r0)],
                             curA[swizzle_acol128(k_hi + 1, r0)],
                             curA[swizzle_acol128(k_hi + 2, r0)],
                             curA[swizzle_acol128(k_hi + 3, r0)]);
        ra[mi][3] = pack4_i8(curA[swizzle_acol128(k_hi + 0, r1)],
                             curA[swizzle_acol128(k_hi + 1, r1)],
                             curA[swizzle_acol128(k_hi + 2, r1)],
                             curA[swizzle_acol128(k_hi + 3, r1)]);
      }

      // Load 4 B-fragments (each 8x32 -> 2 uint32s via 32-bit aligned LDS!)
      uint32_t rb[4][2];
#pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        int col_b = warp_n * 32 + ni * 8 + group_id_lane;
        rb[ni][0] = *reinterpret_cast<const uint32_t *>(
            &curB[swizzle64(col_b, k_lo)]);
        rb[ni][1] = *reinterpret_cast<const uint32_t *>(
            &curB[swizzle64(col_b, k_hi)]);
      }

      // 4 x 4 = 16 IMMA.16832.S8.S8 instructions (non-saturating)
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
          uint32_t d0 = uint32_t(acc[mi][ni][0]);
          uint32_t d1 = uint32_t(acc[mi][ni][1]);
          uint32_t d2 = uint32_t(acc[mi][ni][2]);
          uint32_t d3 = uint32_t(acc[mi][ni][3]);
          SM80_16x8x32_S32S8S8S32_TN::fma(
              d0, d1, d2, d3, ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3],
              rb[ni][0], rb[ni][1], d0, d1, d2, d3);
          acc[mi][ni][0] = int32_t(d0);
          acc[mi][ni][1] = int32_t(d1);
          acc[mi][ni][2] = int32_t(d2);
          acc[mi][ni][3] = int32_t(d3);
        }
      }
    }

    if constexpr (Reduce && !SingleChunk) {
      ++tiles_in_chunk;
      if (tiles_in_chunk == chunk_tiles || kt + 1 == num_k_tiles) {
#pragma unroll
        for (int mi = 0; mi < 4; ++mi)
#pragma unroll
          for (int ni = 0; ni < 4; ++ni)
#pragma unroll
            for (int c = 0; c < 4; ++c) {
              res[mi][ni][c] = addmod(res[mi][ni][c], reduce_acc(acc[mi][ni][c], p), p);
              acc[mi][ni][c] = 0;
            }
        tiles_in_chunk = 0;
      }
    }
    __syncthreads();
  }

  // Epilogue: PTX m16n8k32 C fragment layout:
  // c0: (groupID, 2*tid_in_grp), c1: (groupID, 2*tid_in_grp+1)
  // c2: (groupID+8, 2*tid_in_grp), c3: (groupID+8, 2*tid_in_grp+1)
#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    int64_t r0 = m0 + warp_m * 64 + mi * 16 + group_id_lane;
    int64_t r1 = r0 + 8;
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      int64_t c0 = n0 + warp_n * 32 + ni * 8 + 2 * tid_in_grp;
      int64_t c1 = c0 + 1;
      auto emit = [&](int64_t gr, int64_t gc, int cidx) {
        if (gr < m && gc < n) {
          uint8_t out_v;
          if constexpr (!Reduce)
            out_v = uint8_t(acc[mi][ni][cidx] & 0xff);
          else if constexpr (SingleChunk)
            out_v = uint8_t(reduce_acc(acc[mi][ni][cidx], p));
          else
            out_v = uint8_t(res[mi][ni][cidx]);
          Rp[gr + gc * ldr] = out_v;
        }
      };
      emit(r0, c0, 0);
      emit(r0, c1, 1);
      emit(r1, c0, 2);
      emit(r1, c1, 3);
    }
  }
}

template <bool Reduce>
int dispatch_modgemm(cudaStream_t s, const ModGemmConfig &cfg, uint32_t p,
                     int64_t m, int64_t n, int64_t k, const int8_t *Ap,
                     const int8_t *Bp, uint8_t *Rp, int64_t ldr) {
  if (m <= 0 || n <= 0 || k <= 0 || ldr < m || !Ap || !Bp || !Rp)
    return 1;
  if (cfg.tile_k != 64 || cfg.stages < 2)
    return 1;
  if constexpr (Reduce) {
    if (p < 3 || p > 255 || cfg.chunk <= 0 || (cfg.chunk % cfg.tile_k) != 0)
      return 1;
  }
  int chunk_tiles = Reduce ? (cfg.chunk / cfg.tile_k) : 1;

  if (cfg.tile_m == 128 && cfg.tile_n == 128) {
    int64_t gx = (m + 127) / 128;
    int64_t gy = (n + 127) / 128;
    if (gx > INT32_MAX || gy > 65535)
      return 1;
    dim3 grid(static_cast<unsigned>(gx), static_cast<unsigned>(gy));
    dim3 block(256);
    if (!Reduce || k <= int64_t(cfg.chunk)) {
      modgemm_128x128_kernel<Reduce, true>
          <<<grid, block, 0, s>>>(p, m, n, k, chunk_tiles, Ap, Bp, Rp, ldr);
    } else {
      modgemm_128x128_kernel<Reduce, false>
          <<<grid, block, 0, s>>>(p, m, n, k, chunk_tiles, Ap, Bp, Rp, ldr);
    }
    return cudaGetLastError() == cudaSuccess ? 0 : 2;
  }

  auto launch = [&](auto bm_c, auto bn_c, auto wm_c, auto wn_c) -> int {
    constexpr int BM = decltype(bm_c)::value;
    constexpr int BN = decltype(bn_c)::value;
    constexpr int WM = decltype(wm_c)::value;
    constexpr int WN = decltype(wn_c)::value;
    int64_t gx = (m + BM - 1) / BM;
    int64_t gy = (n + BN - 1) / BN;
    if (gx > INT32_MAX || gy > 65535)
      return 1;
    dim3 grid(static_cast<unsigned>(gx), static_cast<unsigned>(gy));
    dim3 block(WM * WN * 32);
    modgemm_kernel<BM, BN, WM, WN, Reduce>
        <<<grid, block, 0, s>>>(p, m, n, k, chunk_tiles, Ap, Bp, Rp, ldr);
    return cudaGetLastError() == cudaSuccess ? 0 : 2;
  };

  if (cfg.tile_m == 32 && cfg.tile_n == 32)
    return launch(Int<32>{}, Int<32>{}, Int<2>{}, Int<2>{});
  if (cfg.tile_m == 64 && cfg.tile_n == 32)
    return launch(Int<64>{}, Int<32>{}, Int<2>{}, Int<2>{});
  if (cfg.tile_m == 64 && cfg.tile_n == 64)
    return launch(Int<64>{}, Int<64>{}, Int<2>{}, Int<2>{});
  if (cfg.tile_m == 128 && cfg.tile_n == 64)
    return launch(Int<128>{}, Int<64>{}, Int<4>{}, Int<2>{});
  return 1;
}

} // namespace

__device__ __forceinline__ void ldmatrix_x4(uint32_t &r0, uint32_t &r1,
                                            uint32_t &r2, uint32_t &r3,
                                            const void *smem_ptr) {
  uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(addr));
}

struct BatchModParam {
  int s;
  uint32_t p[24];
  int chunk_tiles[24];
  int batch = 1; // plane z belongs to modulus z / batch
};

// High-throughput 128x128x64 TN INT8 kernel:
// - 256 threads (2x4 warps, 64x32/warp -> 64 acc regs -> ~128 regs/thr -> 2 CTAs/SM = 16 warps/SM!)
// - 3-stage 16-byte cp.async + branch-free pointer-increment K-loop on aligned tiles
// - Register double-buffered ldmatrix.x4 across kk=0,32 with single __syncthreads() per K-tile
// - 3D grid (blockIdx.z = modulus index l) eliminates per-modulus wave-tail quantization
template <bool SingleChunk>
__global__ void __launch_bounds__(256, 2)
modgemm_tn_128x128_kernel(BatchModParam bm_param, int64_t m, int64_t n,
                          int64_t k, const int8_t *__restrict__ Ap_all,
                          const int8_t *__restrict__ Bp_all,
                          uint8_t *__restrict__ Rp_all, int64_t ldr) {
  constexpr int BM = 128, BN = 128, BK = 64, Stages = 3, Threads = 256;

  int plane = int(blockIdx.z), l_mod = plane / bm_param.batch;
  uint32_t p = bm_param.p[l_mod];
  int chunk_tiles = bm_param.chunk_tiles[l_mod];

  const int8_t *__restrict__ Ap = Ap_all + int64_t(plane) * m * k;
  const int8_t *__restrict__ Bp = Bp_all + int64_t(plane) * k * n;
  uint8_t *__restrict__ Rp = Rp_all + int64_t(plane) * ldr * n;

  // L2 CTA swizzle along M in groups of 8
  int grid_m = int((m + BM - 1) / BM);
  int grid_n = int((n + BN - 1) / BN);
  int linear = blockIdx.x + blockIdx.y * gridDim.x;
  constexpr int kGroupM = 8;
  int group_size = kGroupM * grid_n;
  int group_id = linear / group_size;
  int first_m = group_id * kGroupM;
  int gm_size = min(grid_m - first_m, kGroupM);
  int rem = linear % group_size;
  int bm = first_m + (rem % gm_size);
  int bn = rem / gm_size;
  if (bm >= grid_m || bn >= grid_n)
    return;

  int64_t m0 = int64_t(bm) * BM;
  int64_t n0 = int64_t(bn) * BN;

  __shared__ alignas(16) int8_t sA[Stages][BM * BK]; // 3 x 8 KiB = 24 KiB
  __shared__ alignas(16) int8_t sB[Stages][BN * BK]; // 3 x 8 KiB = 24 KiB

  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int warp_m = warp >> 2; // 0..1 (64 rows each = 4 x 16)
  int warp_n = warp & 3;  // 0..3 (32 cols each = 4 x 8)
  int group_id_lane = lane >> 2;
  int tid_in_grp = lane & 3;

  // Precompute per-thread 16B cp.async offsets (2 loads for A, 2 loads for B)
  int ck_t = (tid & 3) * 16;
  int r_t0 = tid >> 2;        // 0..63
  int r_t1 = r_t0 + 64;       // 64..127
  int smem_off0 = swizzle64(r_t0, ck_t);
  int smem_off1 = swizzle64(r_t1, ck_t);

  bool fast_path = ((k & 63) == 0) && ((m0 + BM) <= m) && ((n0 + BN) <= n) &&
                   ((reinterpret_cast<uintptr_t>(Ap) & 15) == 0) &&
                   ((reinterpret_cast<uintptr_t>(Bp) & 15) == 0);

  const int8_t *gA0 = Ap + (m0 + r_t0) * k + ck_t;
  const int8_t *gA1 = Ap + (m0 + r_t1) * k + ck_t;
  const int8_t *gB0 = Bp + (n0 + r_t0) * k + ck_t;
  const int8_t *gB1 = Bp + (n0 + r_t1) * k + ck_t;

  auto issue_fast = [&](int stage, int64_t k_off) {
    cp_async16(&sA[stage][smem_off0], gA0 + k_off);
    cp_async16(&sA[stage][smem_off1], gA1 + k_off);
    cp_async16(&sB[stage][smem_off0], gB0 + k_off);
    cp_async16(&sB[stage][smem_off1], gB1 + k_off);
    cp_async_commit();
  };

  auto issue_slow = [&](int stage, int64_t k0) {
    for (int idx = tid; idx < BM * BK; idx += Threads) {
      int ck = idx & 63;
      int rm = idx >> 6;
      int64_t gm = m0 + rm, gk = k0 + ck;
      sA[stage][swizzle64(rm, ck)] =
          (gm < m && gk < k) ? Ap[gm * k + gk] : int8_t(0);
    }
    for (int idx = tid; idx < BN * BK; idx += Threads) {
      int ck = idx & 63;
      int rn = idx >> 6;
      int64_t gn = n0 + rn, gk = k0 + ck;
      sB[stage][swizzle64(rn, ck)] =
          (gn < n && gk < k) ? Bp[gn * k + gk] : int8_t(0);
    }
    cp_async_commit();
  };

  int64_t num_k_tiles = (k + BK - 1) / BK;
  int prefetch = int(min<int64_t>(num_k_tiles, Stages - 1));
  if (fast_path) {
    for (int s = 0; s < prefetch; ++s)
      issue_fast(s, int64_t(s) * BK);
  } else {
    for (int s = 0; s < prefetch; ++s)
      issue_slow(s, int64_t(s) * BK);
  }

  // 4 M-atoms x 4 N-atoms x 4 int32s = 64 registers/thread (zero spill, 16 warps/SM)
  int32_t acc[4][4][4];
#pragma unroll
  for (int mi = 0; mi < 4; ++mi)
#pragma unroll
    for (int ni = 0; ni < 4; ++ni)
#pragma unroll
      for (int c = 0; c < 4; ++c)
        acc[mi][ni][c] = 0;

  uint32_t res[(!SingleChunk) ? 4 : 1][(!SingleChunk) ? 4 : 1][4];
  if constexpr (!SingleChunk) {
#pragma unroll
    for (int mi = 0; mi < 4; ++mi)
#pragma unroll
      for (int ni = 0; ni < 4; ++ni)
#pragma unroll
        for (int c = 0; c < 4; ++c)
          res[mi][ni][c] = 0;
  }

  // Precompute ldmatrix SMEM offsets for kk=0 and kk=32
  int a_col0 = (lane >> 4) << 4;
  int a_col1 = 32 + a_col0;
  int b_col0 = ((lane >> 3) & 1) << 4;
  int b_col1 = 32 + b_col0;
  int a_off0[4], a_off1[4], b_off0[2], b_off1[2];
#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    int a_row = warp_m * 64 + mi * 16 + (lane & 15);
    a_off0[mi] = swizzle64(a_row, a_col0);
    a_off1[mi] = swizzle64(a_row, a_col1);
  }
#pragma unroll
  for (int ni2 = 0; ni2 < 2; ++ni2) {
    int b_row = warp_n * 32 + ni2 * 16 + ((lane >> 4) * 8) + (lane & 7);
    b_off0[ni2] = swizzle64(b_row, b_col0);
    b_off1[ni2] = swizzle64(b_row, b_col1);
  }

  auto load_k0 = [&](int stage, uint32_t ra[4][4], uint32_t rb[4][2]) {
    const int8_t *curA = sA[stage];
    const int8_t *curB = sB[stage];
#pragma unroll
    for (int mi = 0; mi < 4; ++mi)
      ldmatrix_x4(ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], &curA[a_off0[mi]]);
#pragma unroll
    for (int ni2 = 0; ni2 < 2; ++ni2)
      ldmatrix_x4(rb[ni2 * 2][0], rb[ni2 * 2][1], rb[ni2 * 2 + 1][0],
                  rb[ni2 * 2 + 1][1], &curB[b_off0[ni2]]);
  };

  auto load_k1 = [&](int stage, uint32_t ra[4][4], uint32_t rb[4][2]) {
    const int8_t *curA = sA[stage];
    const int8_t *curB = sB[stage];
#pragma unroll
    for (int mi = 0; mi < 4; ++mi)
      ldmatrix_x4(ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], &curA[a_off1[mi]]);
#pragma unroll
    for (int ni2 = 0; ni2 < 2; ++ni2)
      ldmatrix_x4(rb[ni2 * 2][0], rb[ni2 * 2][1], rb[ni2 * 2 + 1][0],
                  rb[ni2 * 2 + 1][1], &curB[b_off1[ni2]]);
  };

  auto mma_step = [&](const uint32_t ra[4][4], const uint32_t rb[4][2]) {
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
#pragma unroll
      for (int ni_raw = 0; ni_raw < 4; ++ni_raw) {
        int ni = (mi & 1) ? (3 - ni_raw) : ni_raw;
        uint32_t d0 = uint32_t(acc[mi][ni][0]);
        uint32_t d1 = uint32_t(acc[mi][ni][1]);
        uint32_t d2 = uint32_t(acc[mi][ni][2]);
        uint32_t d3 = uint32_t(acc[mi][ni][3]);
        SM80_16x8x32_S32S8S8S32_TN::fma(
            d0, d1, d2, d3, ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3],
            rb[ni][0], rb[ni][1], d0, d1, d2, d3);
        acc[mi][ni][0] = int32_t(d0);
        acc[mi][ni][1] = int32_t(d1);
        acc[mi][ni][2] = int32_t(d2);
        acc[mi][ni][3] = int32_t(d3);
      }
    }
  };

  // Single-buffered ldmatrix registers (24 regs instead of 48 -> ZERO spill at 128 regs/thr, 16 warps/SM!)
  uint32_t ra[4][4];
  uint32_t rb[4][2];

  auto compute_stage = [&](int stage) {
    load_k0(stage, ra, rb);
    mma_step(ra, rb);
    load_k1(stage, ra, rb);
    mma_step(ra, rb);
  };

  if (num_k_tiles > 0) {
    if (prefetch > 1)
      cp_async_wait<1>();
    else
      cp_async_wait<0>();
    __syncthreads();
  }

  int tiles_in_chunk = 0;
  if (fast_path && SingleChunk) {
    int stage = 0;
    for (int64_t kt = 0; kt < num_k_tiles; ++kt) {
      int64_t k_load = kt + (Stages - 1);
      if (k_load < num_k_tiles) {
        int load_stage = (stage + Stages - 1) % Stages;
        issue_fast(load_stage, k_load * BK);
      }
      compute_stage(stage);
      if (kt + 1 < num_k_tiles) {
        stage = (stage + 1 == Stages) ? 0 : stage + 1;
        if (k_load < num_k_tiles)
          cp_async_wait<Stages - 2>();
        else
          cp_async_wait<0>();
        __syncthreads();
      }
    }
  } else {
    for (int64_t kt = 0; kt < num_k_tiles; ++kt) {
      int stage = int(kt % Stages);
      int64_t k_load = kt + (Stages - 1);
      if (k_load < num_k_tiles) {
        if (fast_path)
          issue_fast(int(k_load % Stages), k_load * BK);
        else
          issue_slow(int(k_load % Stages), k_load * BK);
      }
      compute_stage(stage);

      if constexpr (!SingleChunk) {
        ++tiles_in_chunk;
        if (tiles_in_chunk == chunk_tiles || kt + 1 == num_k_tiles) {
#pragma unroll
          for (int mi = 0; mi < 4; ++mi)
#pragma unroll
            for (int ni = 0; ni < 4; ++ni)
#pragma unroll
              for (int c = 0; c < 4; ++c) {
                res[mi][ni][c] =
                    addmod(res[mi][ni][c], reduce_acc(acc[mi][ni][c], p), p);
                acc[mi][ni][c] = 0;
              }
          tiles_in_chunk = 0;
        }
      }

      if (kt + 1 < num_k_tiles) {
        if (k_load < num_k_tiles)
          cp_async_wait<Stages - 2>();
        else
          cp_async_wait<0>();
        __syncthreads();
      }
    }
  }

#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    int64_t r0 = m0 + warp_m * 64 + mi * 16 + group_id_lane;
    int64_t r1 = r0 + 8;
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      int64_t c0 = n0 + warp_n * 32 + ni * 8 + 2 * tid_in_grp;
      int64_t c1 = c0 + 1;
      auto emit = [&](int64_t gr, int64_t gc, int cidx) {
        if (gr < m && gc < n) {
          uint8_t out_v;
          if constexpr (SingleChunk)
            out_v = uint8_t(reduce_acc(acc[mi][ni][cidx], p));
          else
            out_v = uint8_t(res[mi][ni][cidx]);
          Rp[gr + gc * ldr] = out_v;
        }
      };
      emit(r0, c0, 0);
      emit(r0, c1, 1);
      emit(r1, c0, 2);
      emit(r1, c1, 3);
    }
  }
}

int modgemm_tn_batched_cpasync(cudaStream_t s, int num_moduli,
                               const uint32_t *moduli, const int *chunks,
                               int64_t m, int64_t n, int64_t k,
                               const int8_t *Ap_all, const int8_t *Bp_all,
                               uint8_t *Rp_all, int64_t ldr, int batch) {
  if (num_moduli < 1 || num_moduli > 24 || !moduli || !chunks || m <= 0 ||
      n <= 0 || k <= 0 || ldr < m || !Ap_all || !Bp_all || !Rp_all ||
      batch < 1 || batch > 65535 / num_moduli)
    return 1;
  BatchModParam bm{};
  bm.s = num_moduli;
  bm.batch = batch;
  bool all_single = true;
  for (int l = 0; l < num_moduli; ++l) {
    if (moduli[l] < 3 || moduli[l] > 255 || chunks[l] <= 0 ||
        (chunks[l] % 64) != 0)
      return 1;
    bm.p[l] = moduli[l];
    bm.chunk_tiles[l] = chunks[l] / 64;
    if (k > int64_t(chunks[l]))
      all_single = false;
  }
  int64_t gx = (m + 127) / 128;
  int64_t gy = (n + 127) / 128;
  if (gx > INT32_MAX || gy > 65535)
    return 1;
  dim3 grid(static_cast<unsigned>(gx), static_cast<unsigned>(gy),
            static_cast<unsigned>(num_moduli * batch));
  dim3 block(256);
  if (all_single) {
    modgemm_tn_128x128_kernel<true>
        <<<grid, block, 0, s>>>(bm, m, n, k, Ap_all, Bp_all, Rp_all, ldr);
  } else {
    modgemm_tn_128x128_kernel<false>
        <<<grid, block, 0, s>>>(bm, m, n, k, Ap_all, Bp_all, Rp_all, ldr);
  }
  return cudaGetLastError() == cudaSuccess ? 0 : 2;
}

namespace {
using namespace tma;
// Returns 0 = launched, 1 = shape / alignment not supported (nothing launched),
// 2 = CUDA error.
int launch_tma(cudaStream_t s, int num, int batch, const uint32_t *moduli,
                  const int *chunks, int64_t m, int64_t n, int64_t k,
                  const int8_t *A, const int8_t *B, uint8_t *R, int64_t ldr) {
  const auto addr = reinterpret_cast<uintptr_t>(A) | reinterpret_cast<uintptr_t>(B);
  if (batch < 1 || batch > 65535 / num || !available())
    return 1;
  const int planes = num * batch;
  if (k % 16 || addr % 16 || k > INT32_MAX - BK || m > INT32_MAX / planes - BM ||
      n > INT32_MAX / planes - BN)
    return 1;
  Moduli mod{};
  mod.batch = batch;
  mod.group = forced_group ? forced_group : kGroupM;
  bool single = true;
  for (int l = 0; l < num; ++l) {
    mod.p[l] = moduli[l];
    mod.inv[l] = uint32_t((1ull << 32) / moduli[l]);
    mod.off[l] = (1u << 31) % moduli[l];
    // One tile below the safe chunk: K R^2 + 2R stays below 2^31 because
    // 2R <= 128 R^2 (the carried residue is at most p - 1 = 2R).
    mod.chunk_tiles[l] = chunks[l] / BK - 1;
    if (k > chunks[l]) {
      single = false;
      if (mod.chunk_tiles[l] < 1)
        return 1;
    }
  }
  if (!single)
    for (int l = 0; l < num; ++l)
      if (mod.chunk_tiles[l] < 1)
        return 1;
  const int rows = block_rows(m, n, planes, 1.10);
  const int64_t gx = (m + rows - 1) / rows, gy = (n + BN - 1) / BN;
  CUtensorMap map_a, map_b;
  if (gy > 65535 || gx * gy > INT32_MAX || !encode_map(&map_a, A, m * planes, k, rows) ||
      !encode_map(&map_b, B, n * planes, k, BN))
    return 1;
  auto *fn = rows == 128 ? (single ? kernel<kOneChunk, NoSink, 128> : kernel<kChunks, NoSink, 128>)
                         : (single ? kernel<kOneChunk> : kernel<kChunks>);
  return launch_dynamic(fn, smem_bytes(rows), [&] {
    fn<<<dim3(unsigned(gx), unsigned(gy), unsigned(planes)), rows, smem_bytes(rows), s>>>(
        mod, map_a, map_b, int(m), int(n), int(k), R, ldr, NoSink{});
  });
}
} // namespace

int modgemm_tn_batched(cudaStream_t s, int num_moduli, const uint32_t *moduli,
                       const int *chunks, int64_t m, int64_t n, int64_t k,
                       const int8_t *Ap_all, const int8_t *Bp_all,
                       uint8_t *Rp_all, int64_t ldr, int batch) {
  // 128 x 128 blocks waste less on short M; the TMA kernel needs K % 16 == 0.
  if (m > 128 && n > 0 && k > 0 && ldr >= m && num_moduli >= 1 &&
      num_moduli <= 24 && moduli && chunks && Ap_all && Bp_all && Rp_all) {
    bool valid = true;
    for (int l = 0; l < num_moduli; ++l)
      valid = valid && moduli[l] >= 3 && moduli[l] <= 255 && chunks[l] > 0 &&
              chunks[l] % 64 == 0;
    if (valid) {
      int rc = launch_tma(s, num_moduli, batch, moduli, chunks, m, n, k, Ap_all,
                           Bp_all, Rp_all, ldr);
      if (rc != 1)
        return rc;
    }
  }
  return modgemm_tn_batched_cpasync(s, num_moduli, moduli, chunks, m, n, k,
                                    Ap_all, Bp_all, Rp_all, ldr, batch);
}

int modgemm_tn(cudaStream_t s, const ModGemmConfig &cfg, uint32_t p, int64_t m,
               int64_t n, int64_t k, const int8_t *Ap_rowmajor,
               const int8_t *Bp_colmajor, uint8_t *Rp, int64_t ldr) {
  return modgemm_tn_batched(s, 1, &p, &cfg.chunk, m, n, k, Ap_rowmajor,
                            Bp_colmajor, Rp, ldr);
}

int modgemm(cudaStream_t s, const ModGemmConfig &cfg, uint32_t p, int64_t m,
            int64_t n, int64_t k, const int8_t *Ap, const int8_t *Bp,
            uint8_t *Rp, int64_t ldr) {
  return dispatch_modgemm<true>(s, cfg, p, m, n, k, Ap, Bp, Rp, ldr);
}

int modgemm_noreduce(cudaStream_t s, const ModGemmConfig &cfg, int64_t m,
                     int64_t n, int64_t k, const int8_t *Ap, const int8_t *Bp,
                     uint8_t *Rp, int64_t ldr) {
  return dispatch_modgemm<false>(s, cfg, 255, m, n, k, Ap, Bp, Rp, ldr);
}

} // namespace residuum::sm120
