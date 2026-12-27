#include "fused_v1.h"
#include "arithmetic/crt/wide_uint.h"
#include "arithmetic/rns/residue.h"
#include "arithmetic/rounding/binary64.h"
#include "arithmetic/rounding/epilogue.h"
#include <cute/tensor.hpp>

namespace residuum::sm120 {
namespace {

using namespace cute;
using namespace residuum::arith;

__device__ __forceinline__ int swizzle64(int r, int c) {
  return r * 64 + (c ^ ((r & 3) << 4));
}

__device__ __forceinline__ void cp_async16(void *smem_dst,
                                           const void *gmem_src) {
  uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(addr),
               "l"(gmem_src));
}

__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::);
}

template <int N> __device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t &r0, uint32_t &r1,
                                            uint32_t &r2, uint32_t &r3,
                                            const void *smem_ptr) {
  uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(addr));
}

struct ChunkParam {
  int tiles[basis::kMaxModuli];
};

// V1 Fused 64x32x64 CRT-E kernel:
// 128 threads (2x2 warps, each warp 32x16 = 2x2 MMA atoms = 16 outputs/thread).
// Register-resident WideUint<N> CRT state (16 x 5 = 80 regs for s=16),
// 3-stage cp.async SMEM = 18 KiB -> high occupancy, zero global residue traffic.
template <int N, bool SingleChunk, int Mode>
__global__ void __launch_bounds__(128, 3)
fused_v1_64x32_kernel(basis::Table t, ChunkParam chunks, int64_t m, int64_t n,
                      int64_t k, const int8_t *__restrict__ Ap_all,
                      const int8_t *__restrict__ Bp_all,
                      const int32_t *__restrict__ a_exp,
                      const int32_t *__restrict__ b_exp,
                      uint64_t *__restrict__ C, int64_t ldc,
                      Epilogue epi) {
  constexpr int BM = 64, BN = 32, BK = 64, Stages = 3, Threads = 128;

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

  __shared__ alignas(16) int8_t sA[Stages][BM * BK]; // 3 x 4 KiB = 12 KiB
  __shared__ alignas(16) int8_t sB[Stages][BN * BK]; // 3 x 2 KiB = 6 KiB

  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int warp_m = warp >> 1; // 0..1 (32 rows each = 2 x 16)
  int warp_n = warp & 1;  // 0..1 (16 cols each = 2 x 8)
  int group_id_lane = lane >> 2;
  int tid_in_grp = lane & 3;

  // Register-resident CRT-E wide accumulators: 2 x 2 x 4 = 16 outputs/thread
  WideUint<N> crt[2][2][4];
#pragma unroll
  for (int mi = 0; mi < 2; ++mi)
#pragma unroll
    for (int ni = 0; ni < 2; ++ni)
#pragma unroll
      for (int c = 0; c < 4; ++c)
#pragma unroll
        for (int limb = 0; limb < N; ++limb)
          crt[mi][ni][c].limb[limb] = 0;

  int64_t plane_a = m * k;
  int64_t plane_b = k * n;
  int64_t num_k_tiles = (k + BK - 1) / BK;

  bool aligned_a_base = ((k & 15) == 0) && ((m0 + BM) <= m);
  bool aligned_b_base = ((k & 15) == 0) && ((n0 + BN) <= n);

  uint32_t sum_pm1 = 0;

  // Outer loop over all s moduli: complete K per modulus, then update CRT-E!
  for (int l = 0; l < t.s; ++l) {
    uint32_t p = t.moduli[l];
    sum_pm1 += p - 1;
    int chunk_tiles = chunks.tiles[l];
    const int8_t *Ap = Ap_all + int64_t(l) * plane_a;
    const int8_t *Bp = Bp_all + int64_t(l) * plane_b;
    bool aligned_a =
        aligned_a_base && ((reinterpret_cast<uintptr_t>(Ap) & 15) == 0);
    bool aligned_b =
        aligned_b_base && ((reinterpret_cast<uintptr_t>(Bp) & 15) == 0);

    auto issue_stage = [&](int stage, int64_t k0) {
      bool full_k = (k0 + BK <= k);
      // sA: 64 x 64 = 256 uint4s / 128 threads = 2 per thread
      if (aligned_a && full_k) {
#pragma unroll
        for (int it = 0; it < 2; ++it) {
          int idx = tid + it * Threads;
          int ck = (idx & 3) * 16;
          int rm = idx >> 2;
          cp_async16(&sA[stage][swizzle64(rm, ck)],
                     Ap + (m0 + rm) * k + (k0 + ck));
        }
      } else {
        for (int idx = tid; idx < BM * BK; idx += Threads) {
          int ck = idx & 63;
          int rm = idx >> 6;
          int64_t gm = m0 + rm, gk = k0 + ck;
          sA[stage][swizzle64(rm, ck)] =
              (gm < m && gk < k) ? Ap[gm * k + gk] : int8_t(0);
        }
      }
      // sB: 32 x 64 = 128 uint4s / 128 threads = 1 per thread
      if (aligned_b && full_k) {
        int ck = (tid & 3) * 16;
        int rn = tid >> 2;
        cp_async16(&sB[stage][swizzle64(rn, ck)],
                   Bp + (n0 + rn) * k + (k0 + ck));
      } else {
        for (int idx = tid; idx < BN * BK; idx += Threads) {
          int ck = idx & 63;
          int rn = idx >> 6;
          int64_t gn = n0 + rn, gk = k0 + ck;
          sB[stage][swizzle64(rn, ck)] =
              (gn < n && gk < k) ? Bp[gn * k + gk] : int8_t(0);
        }
      }
      cp_async_commit();
    };

    int32_t acc[2][2][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
      for (int ni = 0; ni < 2; ++ni)
#pragma unroll
        for (int c = 0; c < 4; ++c)
          acc[mi][ni][c] = 0;

    uint32_t res[(!SingleChunk) ? 2 : 1][(!SingleChunk) ? 2 : 1][4];
    if constexpr (!SingleChunk) {
#pragma unroll
      for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int ni = 0; ni < 2; ++ni)
#pragma unroll
          for (int c = 0; c < 4; ++c)
            res[mi][ni][c] = 0;
    }

    int prefetch = int(min<int64_t>(num_k_tiles, Stages - 1));
    for (int st = 0; st < prefetch; ++st)
      issue_stage(st, int64_t(st) * BK);

    if (num_k_tiles > 0) {
      if (prefetch > 1)
        cp_async_wait<1>();
      else
        cp_async_wait<0>();
      __syncthreads();
    }

    int tiles_in_chunk = 0;
    for (int64_t kt = 0; kt < num_k_tiles; ++kt) {
      int stage = int(kt % Stages);
      const int8_t *curA = sA[stage];
      const int8_t *curB = sB[stage];

      int64_t k_load = kt + (Stages - 1);
      if (k_load < num_k_tiles)
        issue_stage(int(k_load % Stages), k_load * BK);

#pragma unroll
      for (int kk = 0; kk < 64; kk += 32) {
        uint32_t ra[2][4];
        uint32_t rb[2][2];
        int a_col = kk + ((lane >> 4) << 4);
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          int a_row = warp_m * 32 + mi * 16 + (lane & 15);
          ldmatrix_x4(ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3],
                      &curA[swizzle64(a_row, a_col)]);
        }
        int b_col = kk + (((lane >> 3) & 1) << 4);
        int b_row = warp_n * 16 + ((lane >> 4) * 8) + (lane & 7);
        ldmatrix_x4(rb[0][0], rb[0][1], rb[1][0], rb[1][1],
                    &curB[swizzle64(b_row, b_col)]);

#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
          for (int ni = 0; ni < 2; ++ni) {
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

      if constexpr (!SingleChunk) {
        ++tiles_in_chunk;
        if (tiles_in_chunk == chunk_tiles || kt + 1 == num_k_tiles) {
#pragma unroll
          for (int mi = 0; mi < 2; ++mi)
#pragma unroll
            for (int ni = 0; ni < 2; ++ni)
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

    // Complete K finished for modulus l -> incremental CRT-E update in registers!
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
      for (int ni = 0; ni < 2; ++ni) {
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          uint32_t rl;
          if constexpr (SingleChunk)
            rl = reduce_acc(acc[mi][ni][c], p);
          else
            rl = res[mi][ni][c];
          mul_add_small<N>(crt[mi][ni][c], t.weights[l], rl);
        }
      }
    }
    __syncthreads();
  }

  // Final CRT-E mod_center + single RNE binary64 pack -> write C directly!
#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    int64_t r0 = m0 + warp_m * 32 + mi * 16 + group_id_lane;
    int64_t r1 = r0 + 8;
    int32_t ea0 = (r0 < m) ? a_exp[r0] : 0;
    int32_t ea1 = (r1 < m) ? a_exp[r1] : 0;
#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
      int64_t c0 = n0 + warp_n * 16 + ni * 8 + 2 * tid_in_grp;
      int64_t c1 = c0 + 1;
      int32_t eb0 = (c0 < n) ? b_exp[c0] : 0;
      int32_t eb1 = (c1 < n) ? b_exp[c1] : 0;

      auto emit = [&](int64_t gr, int64_t gc, int32_t ea, int32_t eb,
                      int cidx) {
        if (gr < m && gc < n) {
          bool neg = mod_center<N>(crt[mi][ni][cidx], t.P, sum_pm1);
          uint64_t tbits = pack_rne(crt[mi][ni][cidx].limb, N, neg, ea + eb);
          uint64_t *dst = C + gc * ldc + gr;
          if constexpr (Mode == 2)
            *dst = epilogue_apply<Mode>(epi, tbits, *dst);
          else
            *dst = epilogue_apply<Mode>(epi, tbits, 0);
        }
      };
      emit(r0, c0, ea0, eb0, 0);
      emit(r0, c1, ea0, eb1, 1);
      emit(r1, c0, ea1, eb0, 2);
      emit(r1, c1, ea1, eb1, 3);
    }
  }
}

} // namespace

int fused_v1(cudaStream_t s, const FusedConfig &cfg, const basis::Table &t,
             int64_t m, int64_t n, int64_t k, const int8_t *Ap_rowmajor,
             const int8_t *Bp_colmajor, const int32_t *a, const int32_t *b,
             double *C, int64_t ldc, const Epilogue &epi) {
  if (epi.mode < 0 || epi.mode > 2)
    return 1;
  if (t.s < 2 || t.s > basis::kMaxModuli || t.crt_e_limbs < 1 ||
      t.crt_e_limbs > basis::kMaxLimbs || m <= 0 || n <= 0 || k <= 0 ||
      ldc < m || !Ap_rowmajor || !Bp_colmajor || !a || !b || !C ||
      cfg.tile_m != 64 || cfg.tile_n != 32 || cfg.tile_k != 64)
    return 1;

  ChunkParam chunks{};
  bool all_single = true;
  for (int l = 0; l < t.s; ++l) {
    if (cfg.chunk[l] <= 0 || (cfg.chunk[l] % 64) != 0)
      return 1;
    chunks.tiles[l] = cfg.chunk[l] / 64;
    if (k > int64_t(cfg.chunk[l]))
      all_single = false;
  }

  int64_t gx = (m + 63) / 64;
  int64_t gy = (n + 31) / 32;
  if (gx > INT32_MAX || gy > 65535)
    return 1;
  dim3 grid(static_cast<unsigned>(gx), static_cast<unsigned>(gy));
  dim3 block(128);
  auto *out = reinterpret_cast<uint64_t *>(C);

  auto launch_mode = [&](auto n_c, auto mode_c) {
    constexpr int N = decltype(n_c)::value;
    constexpr int M = decltype(mode_c)::value;
    if (all_single) {
      fused_v1_64x32_kernel<N, true, M><<<grid, block, 0, s>>>(
          t, chunks, m, n, k, Ap_rowmajor, Bp_colmajor, a, b, out, ldc, epi);
    } else {
      fused_v1_64x32_kernel<N, false, M><<<grid, block, 0, s>>>(
          t, chunks, m, n, k, Ap_rowmajor, Bp_colmajor, a, b, out, ldc, epi);
    }
  };
  auto launch = [&](auto n_c) {
    if (epi.mode == 0)
      launch_mode(n_c, Int<0>{});
    else if (epi.mode == 1)
      launch_mode(n_c, Int<1>{});
    else
      launch_mode(n_c, Int<2>{});
  };

  switch (t.crt_e_limbs) {
  case 1: launch(Int<1>{}); break;
  case 2: launch(Int<2>{}); break;
  case 3: launch(Int<3>{}); break;
  case 4: launch(Int<4>{}); break;
  case 5: launch(Int<5>{}); break;
  case 6: launch(Int<6>{}); break;
  case 7: launch(Int<7>{}); break;
  default: return 1;
  }
  return cudaGetLastError() == cudaSuccess ? 0 : 2;
}

} // namespace residuum::sm120
