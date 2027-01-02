#pragma once
// Batched modular GEMM with TMA loads: 256 x 128 x 128 blocks, 8 warps of
// 64 x 64, two SMEM stages, register double buffering, coalesced uint8 stores.
// Chosen by measurement, see experiments/2026-12-22_modgemm_tma_fulda.
#include "arithmetic/rns/residue.h"
#include <cuda.h>
#include <cuda_runtime.h>
namespace residuum::sm120::tma {
constexpr int BM = 256, BN = 128, BK = 128, Stages = 2, Threads = 256;
constexpr int SA = BM * BK, SB = BN * BK;
constexpr int smem_bytes(int rows) { return Stages * (rows * BK + SB) + Stages * 8; }
constexpr int kSmem = smem_bytes(BM);
constexpr int kGroupM = 4; // blocks of one M group share B tiles in L2
static_assert(Stages * (SA + SB) >= BM * BN); // reused by the epilogue

// Tests and measurements: 128 or 256 forces the rows of a block, 0 = block_rows().
inline int forced_rows = 0;
// The same for the blocks of an M group, 0 = kGroupM. Only the order of the blocks changes.
inline int forced_group = 0;
// The busiest SM decides the time: (blocks per SM, rounded up) x (rows of a block). The same
// work in blocks of 128 rows takes `extra` times as long: 1.10 for residues, 1.22 with the
// |A||B| sink. Measured on an RTX 5090, experiments/2026-12-22_mid_size.
inline int block_rows(int64_t m, int64_t n, int planes, double extra) {
  if (forced_rows)
    return forced_rows;
  int device = 0, sms = 0;
  if (cudaGetDevice(&device) ||
      cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device) || sms < 1)
    return BM;
  auto time = [&](int64_t rows) {
    const int64_t blocks = (m + rows - 1) / rows * ((n + BN - 1) / BN) * planes;
    return double((blocks + sms - 1) / sms * rows);
  };
  return time(128) * extra < time(BM) ? 128 : BM;
}

struct Moduli {
  uint32_t p[24];
  uint32_t inv[24];    // floor(2^32 / p)
  uint32_t off[24];    // (2^31) % p
  int chunk_tiles[24]; // K tiles between reductions
  int batch = 1;       // plane z belongs to modulus z / batch, member z % batch
  int group = kGroupM; // M blocks that run side by side while N advances
};

__device__ __forceinline__ uint32_t smem_addr(const void *x) {
  return uint32_t(__cvta_generic_to_shared(x));
}
__device__ __forceinline__ void ldmatrix(uint32_t *r, const void *ptr) {
  asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(smem_addr(ptr)));
}
// Wrapping (never saturating) INT32 accumulation.
__device__ __forceinline__ void mma(int32_t *c, const uint32_t *a,
                                    const uint32_t *b) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]),
                 "r"(b[1]));
}
// SMEM offset inside a tile: the TMA 128-byte swizzle. The 8 rows of one
// ldmatrix block fall into 8 different 16-byte bank groups.
__device__ __forceinline__ int tile_offset(int r, int c) {
  return r * BK + (c ^ ((r & 7) << 4));
}

// Planes are stored back to back, so row i of plane z is row z * m + i of one
// 2-D tensor. TMA fills k0 >= K with zeros. Rows past the end of a plane read
// the next plane (or zeros) and are never written out.
//
// kMode: residues with one or several INT32 chunks, or the raw wrapped sums
// handed to sink(acc, row, col, m0, n0, smem) instead of being stored. The sink
// owns the first BM * BN bytes of SMEM after its first __syncthreads().
enum { kOneChunk, kChunks, kSink };
struct NoSink {};
// kRows: rows of a block, 256 (8 warps) or 128 (4 warps with the same work each).
template <int kMode, class Sink = NoSink, int kRows = BM>
__global__ void __launch_bounds__(kRows)
kernel(Moduli mod, const __grid_constant__ CUtensorMap map_a,
       const __grid_constant__ CUtensorMap map_b, int m, int n, int k,
       uint8_t *__restrict__ R, int64_t ldr, Sink sink) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 900 // see available()
  constexpr int BM = kRows, SA = BM * BK, Threads = kRows; // of this kernel
  constexpr int WM = BM / 64, WN = 2, H = BK / 32;
  constexpr int TM = BM / WM / 16, TN = BN / WN / 8;
  const int z = blockIdx.z, l = z / mod.batch, gm = gridDim.x, gn = gridDim.y;
  const uint32_t p = mod.p[l], inv = mod.inv[l], off = mod.off[l];
  const int lin = blockIdx.x + blockIdx.y * gm;
  const int group = lin / (mod.group * gn), rem = lin % (mod.group * gn);
  const int width = min(gm - group * mod.group, mod.group);
  const int m0 = (group * mod.group + rem % width) * BM, n0 = rem / width * BN;
  R += int64_t(z) * n * ldr;

  extern __shared__ __align__(1024) int8_t smem[];
  int8_t *const sA = smem, *const sB = smem + Stages * SA;
  auto *const bar = reinterpret_cast<uint64_t *>(smem + Stages * (SA + SB));
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int wm = warp / WN, wn = warp % WN;
  if (tid == 0) {
    for (int i = 0; i < Stages; ++i)
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;"
                   : : "r"(smem_addr(bar + i)));
    asm volatile("fence.mbarrier_init.release.cluster;");
  }
  __syncthreads();

  auto copy = [&](int8_t *dst, const CUtensorMap &map, int c0, int c1, int st) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::"
                 "complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                 : : "r"(smem_addr(dst)), "l"(&map), "r"(c0), "r"(c1),
                     "r"(smem_addr(bar + st))
                 : "memory");
  };
  auto issue = [&](int st, int kt) {
    if (tid)
      return;
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                 : : "r"(smem_addr(bar + st)), "r"(SA + SB) : "memory");
    copy(sA + st * SA, map_a, kt * BK, z * m + m0, st);
    copy(sB + st * SB, map_b, kt * BK, z * n + n0, st);
  };
  auto wait = [&](int st, int phase) {
    int ok;
    do
      asm volatile("{ .reg .pred P; mbarrier.try_wait.parity.shared::cta.b64 P, "
                   "[%1], %2; selp.b32 %0, 1, 0, P; }"
                   : "=r"(ok) : "r"(smem_addr(bar + st)), "r"(phase) : "memory");
    while (!ok);
  };

  int oa[H][TM], ob[H][TN / 2];
#pragma unroll
  for (int h = 0; h < H; ++h) {
#pragma unroll
    for (int i = 0; i < TM; ++i)
      oa[h][i] = tile_offset(wm * TM * 16 + i * 16 + (lane & 15),
                             h * 32 + (lane >> 4) * 16);
#pragma unroll
    for (int j = 0; j < TN / 2; ++j)
      ob[h][j] = tile_offset(wn * TN * 8 + j * 16 + (lane >> 4) * 8 + (lane & 7),
                             h * 32 + ((lane >> 3) & 1) * 16);
  }
  auto load = [&](int st, int h, uint32_t (&a)[TM][4], uint32_t (&b)[TN][2]) {
#pragma unroll
    for (int i = 0; i < TM; ++i)
      ldmatrix(a[i], sA + st * SA + oa[h][i]);
#pragma unroll
    for (int j = 0; j < TN / 2; ++j) {
      uint32_t r[4];
      ldmatrix(r, sB + st * SB + ob[h][j]);
      b[2 * j][0] = r[0], b[2 * j][1] = r[1];
      b[2 * j + 1][0] = r[2], b[2 * j + 1][1] = r[3];
    }
  };
  int32_t acc[TM][TN][4];
#pragma unroll
  for (int i = 0; i < TM; ++i)
#pragma unroll
    for (int j = 0; j < TN; ++j)
#pragma unroll
      for (int c = 0; c < 4; ++c)
        acc[i][j][c] = 0;
  auto compute = [&](const uint32_t (&a)[TM][4], const uint32_t (&b)[TN][2]) {
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
      for (int jj = 0; jj < TN; ++jj) {
        int j = i & 1 ? TN - 1 - jj : jj;
        mma(acc[i][j], a[i], b[j]);
      }
  };

  // Stage kt % Stages holds tile kt. It is refilled only after the
  // __syncthreads that follows the last read of the previous tile.
  const int tiles = (k + BK - 1) / BK;
  for (int i = 0; i < min(Stages - 1, tiles); ++i)
    issue(i, i);
  uint32_t fa[2][TM][4], fb[2][TN][2];
  int stage = 0, phase = 0, left = mod.chunk_tiles[l];
  wait(0, 0);
  load(0, 0, fa[0], fb[0]);
  for (int kt = 0; kt < tiles; ++kt) {
    if (kt + Stages - 1 < tiles)
      issue(stage ? stage - 1 : Stages - 1, kt + Stages - 1);
    const int next = stage + 1 == Stages ? 0 : stage + 1;
#pragma unroll
    for (int h = 0; h < H; ++h) {
      // Fetch the next fragments while the current ones are multiplied.
      if (h + 1 < H) {
        load(stage, h + 1, fa[(h + 1) & 1], fb[(h + 1) & 1]);
      } else if (kt + 1 < tiles) {
        phase ^= next == 0;
        wait(next, phase);
        __syncthreads();
        load(next, 0, fa[0], fb[0]);
      }
      compute(fa[h & 1], fb[h & 1]);
    }
    stage = next;
    if constexpr (kMode == kChunks)
      if (--left == 0) {
        // In place: the canonical residue (< 2R + 1) seeds the next chunk.
        left = mod.chunk_tiles[l];
#pragma unroll
        for (int i = 0; i < TM; ++i)
#pragma unroll
          for (int j = 0; j < TN; ++j)
#pragma unroll
            for (int c = 0; c < 4; ++c)
              acc[i][j][c] = int32_t(arith::reduce_acc_fast(acc[i][j][c], p, inv, off));
      }
  }

  // acc[i][j][c] is element (row, col) of the block.
  auto row = [&](int i, int c) {
    return wm * TM * 16 + i * 16 + (lane >> 2) + (c >> 1) * 8;
  };
  auto col = [&](int j, int c) {
    return wn * TN * 8 + j * 8 + 2 * (lane & 3) + (c & 1);
  };
  if constexpr (kMode == kSink) {
    sink(acc, row, col, m0, n0, reinterpret_cast<uint8_t *>(smem));
    return;
  }
  if (m0 + BM <= m && n0 + BN <= n &&
      ((reinterpret_cast<uintptr_t>(R) | uint64_t(ldr)) & 15) == 0) {
    __syncthreads(); // every warp is done with the tiles
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
      for (int j = 0; j < TN; ++j)
#pragma unroll
        for (int c = 0; c < 4; ++c)
          smem[col(j, c) * BM + row(i, c)] =
              int8_t(arith::reduce_acc_fast(acc[i][j][c], p, inv, off));
    __syncthreads();
#pragma unroll
    for (int v = tid; v < BM * BN / 16; v += Threads) {
      const int q = v / (BM / 16), r = v % (BM / 16) * 16;
      *reinterpret_cast<uint4 *>(R + (n0 + q) * ldr + m0 + r) =
          *reinterpret_cast<const uint4 *>(smem + q * BM + r);
    }
    return;
  }
#pragma unroll
  for (int i = 0; i < TM; ++i)
#pragma unroll
    for (int j = 0; j < TN; ++j)
#pragma unroll
      for (int c = 0; c < 4; ++c)
        if (m0 + row(i, c) < m && n0 + col(j, c) < n)
          R[(n0 + col(j, c)) * ldr + m0 + row(i, c)] =
              uint8_t(arith::reduce_acc_fast(acc[i][j][c], p, inv, off));
#endif
}

// TMA exists since compute capability 9.0; below that the kernel is compiled empty and
// must not be launched.
inline bool available() {
  int device = 0, major = 0;
  return !cudaGetDevice(&device) &&
         !cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) && major >= 9;
}
// Launches kernel fn, which needs so much dynamic SMEM; go() is the launch itself. The limit
// is set once per thread, kernel and device. After cudaDeviceReset it is gone and the launch
// fails: then it is set again. Returns 0 or 2.
template <class Fn, class Go> int launch_dynamic(Fn *fn, int bytes, const Go &go) {
  struct Done {
    const void *fn;
    int device;
  };
  thread_local Done done[32];
  thread_local int count = 0;
  int device = 0;
  if (cudaGetDevice(&device))
    return 2;
  const auto *key = reinterpret_cast<const void *>(fn);
  bool known = false;
  for (int i = 0; i < count; ++i)
    known |= done[i].fn == key && done[i].device == device;
  if (known) {
    go();
    if (cudaGetLastError() == cudaSuccess)
      return 0;
  }
  if (cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) != cudaSuccess)
    return 2;
  if (!known && count < 32)
    done[count++] = {key, device};
  go();
  return cudaGetLastError() == cudaSuccess ? 0 : 2;
}
// The encoder is a driver function; resolving it at run time keeps libcuda out
// of the link line.
inline bool encode_map(CUtensorMap *map, const int8_t *data, int64_t rows,
                       int64_t k, int box_rows) {
  using Fn = CUresult(CUDAAPI *)(
      CUtensorMap *, CUtensorMapDataType, cuuint32_t, void *,
      const cuuint64_t *, const cuuint64_t *, const cuuint32_t *,
      const cuuint32_t *, CUtensorMapInterleave, CUtensorMapSwizzle,
      CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
  static const Fn encode = [] {
    void *f = nullptr;
    cudaDriverEntryPointQueryResult found;
    if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &f, 12000,
                                         cudaEnableDefault, &found) ||
        found != cudaDriverEntryPointSuccess)
      f = nullptr;
    return reinterpret_cast<Fn>(f);
  }();
  const cuuint64_t dim[2] = {cuuint64_t(k), cuuint64_t(rows)};
  const cuuint64_t stride[1] = {cuuint64_t(k)};
  const cuuint32_t box[2] = {BK, cuuint32_t(box_rows)}, step[2] = {1, 1};
  return encode &&
         encode(map, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<int8_t *>(data),
                dim, stride, box, step, CU_TENSOR_MAP_INTERLEAVE_NONE,
                CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

} // namespace residuum::sm120::tma
