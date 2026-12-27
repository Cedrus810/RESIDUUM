// Design-space probe for the batched modular GEMM (full tiles, single chunk).
// Every variant runs back to back on real encoded residues for a fixed time
// while NVML samples SM clock and power, so stalls and power throttling can be
// told apart: util = TOPS / (2048 op/clk/SM * SMs * sampled clock).
// Each variant's R planes must equal the production kernel byte for byte.
#include "arithmetic/bounds/plan_bits.h"
#include "arithmetic/rns/residue.h"
#include "kernels/sm120/encode/encode.h"
#include "kernels/sm120/int8_gemm/modgemm.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda.h>
#include <cutlass/gemm/device/gemm_batched.h>
#include <functional>
#include <nvml.h>
#include <random>
#include <string>
#include <thread>
#include <vector>
using namespace residuum;
using namespace residuum::arith;
#define OK(x)                                                                  \
  do {                                                                         \
    if (int e_ = int(x)) {                                                     \
      fprintf(stderr, "%s:%d rc=%d %s\n", __FILE__, __LINE__, e_, #x);         \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)

struct Params {
  uint32_t p[24];
};

__device__ __forceinline__ void ldm4(uint32_t *r, const void *ptr) {
  uint32_t a = uint32_t(__cvta_generic_to_shared(ptr));
  asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(a));
}
__device__ __forceinline__ void mma(int32_t *c, const uint32_t *a,
                                    const uint32_t *b) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]),
                 "r"(b[1]));
}

// BM x BN x 64 block, WM x WN warps. Shift = 1: conflict-free 64-byte swizzle
// (the TMA one), 0: the production one. Dbl: load the next fragments while the
// current ones are in the tensor core.
template <int BM, int BN, int WM, int WN, int Stages, int Shift, bool Dbl>
__global__ void __launch_bounds__(WM *WN * 32)
probe_kernel(Params prm, int64_t m, int64_t n, int64_t k,
             const int8_t *__restrict__ Ap, const int8_t *__restrict__ Bp,
             uint8_t *__restrict__ Rp, int group_m) {
  constexpr int BK = 64, T = WM * WN * 32, TM = BM / WM / 16, TN = BN / WN / 8;
  constexpr int LA = BM * 4 / T, LB = BN * 4 / T; // 16-byte loads per thread
  static_assert(LA >= 1 && LB >= 1 && TN % 2 == 0);
  const int l = blockIdx.z;
  const uint32_t p = prm.p[l];
  Ap += int64_t(l) * m * k;
  Bp += int64_t(l) * n * k;
  Rp += int64_t(l) * m * n;
  const int gm = gridDim.x, gn = gridDim.y;
  const int lin = blockIdx.x + blockIdx.y * gm;
  const int g = lin / (group_m * gn), rem = lin % (group_m * gn);
  const int width = min(gm - g * group_m, group_m);
  const int64_t m0 = int64_t(g * group_m + rem % width) * BM;
  const int64_t n0 = int64_t(rem / width) * BN;

  extern __shared__ __align__(128) int8_t smem[];
  auto *sA = reinterpret_cast<int8_t(*)[BM * BK]>(smem);
  auto *sB = reinterpret_cast<int8_t(*)[BN * BK]>(smem + Stages * BM * BK);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int wm = warp / WN, wn = warp % WN;
  auto off = [](int r, int c) { return r * 64 + (c ^ (((r >> Shift) & 3) << 4)); };
  const int col = (tid & 3) * 16, row = tid >> 2;
  auto cp = [](void *d, const void *s) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                 : : "r"(uint32_t(__cvta_generic_to_shared(d))), "l"(s));
  };
  auto issue = [&](int stage, int64_t kt) {
#pragma unroll
    for (int j = 0; j < LA; ++j) {
      int r = row + j * (T / 4);
      cp(&sA[stage][off(r, col)], Ap + (m0 + r) * k + kt * BK + col);
    }
#pragma unroll
    for (int j = 0; j < LB; ++j) {
      int r = row + j * (T / 4);
      cp(&sB[stage][off(r, col)], Bp + (n0 + r) * k + kt * BK + col);
    }
    asm volatile("cp.async.commit_group;");
  };
  int oa[2][TM], ob[2][TN / 2];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
#pragma unroll
    for (int i = 0; i < TM; ++i)
      oa[h][i] = off(wm * TM * 16 + i * 16 + (lane & 15), h * 32 + (lane >> 4) * 16);
#pragma unroll
    for (int j = 0; j < TN / 2; ++j)
      ob[h][j] = off(wn * TN * 8 + j * 16 + (lane >> 4) * 8 + (lane & 7),
                     h * 32 + ((lane >> 3) & 1) * 16);
  }
  auto load = [&](int stage, int h, uint32_t (&a)[TM][4], uint32_t (&b)[TN][2]) {
#pragma unroll
    for (int i = 0; i < TM; ++i)
      ldm4(a[i], &sA[stage][oa[h][i]]);
#pragma unroll
    for (int j = 0; j < TN / 2; ++j) {
      uint32_t r[4];
      ldm4(r, &sB[stage][ob[h][j]]);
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

  const int64_t tiles = k / BK;
  for (int s = 0; s < Stages - 1; ++s)
    issue(s, s);
  asm volatile("cp.async.wait_group %0;" : : "n"(Stages - 2));
  __syncthreads();
  uint32_t a0[TM][4], b0[TN][2], a1[TM][4], b1[TN][2];
  int stage = 0;
  if constexpr (Dbl)
    load(0, 0, a0, b0);
  for (int64_t kt = 0; kt < tiles; ++kt) {
    const bool more = kt + Stages - 1 < tiles;
    if (more)
      issue(stage ? stage - 1 : Stages - 1, kt + Stages - 1);
    if constexpr (Dbl) {
      load(stage, 1, a1, b1);
      compute(a0, b0);
    } else {
      load(stage, 0, a0, b0);
      compute(a0, b0);
      load(stage, 1, a0, b0);
      compute(a0, b0);
    }
    stage = stage + 1 == Stages ? 0 : stage + 1;
    if (kt + 1 < tiles) {
      if (more)
        asm volatile("cp.async.wait_group %0;" : : "n"(Stages - 2));
      else
        asm volatile("cp.async.wait_group 0;");
      __syncthreads();
      if constexpr (Dbl)
        load(stage, 0, a0, b0);
    }
    if constexpr (Dbl)
      compute(a1, b1);
  }
#pragma unroll
  for (int i = 0; i < TM; ++i)
#pragma unroll
    for (int j = 0; j < TN; ++j)
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        int64_t r = m0 + wm * TM * 16 + i * 16 + (lane >> 2) + (c >> 1) * 8;
        int64_t q = n0 + wn * TN * 8 + j * 8 + 2 * (lane & 3) + (c & 1);
        Rp[r + q * m] = uint8_t(reduce_acc(acc[i][j][c], p));
      }
}

// TMA version. BK = 64 or 128 bytes per row, swizzled by the TMA itself; one
// 2-D tensor map covers all planes (rows l*m + i). Ep: gather the residues in
// SMEM and store whole columns. Mode 0: complete; 1: no global loads after the
// first tiles (energy ablation, wrong result); 2: also no ldmatrix.
template <int BM, int BN, int WM, int WN, int BK, int Stages, int Ep, int Mode>
__global__ void __launch_bounds__(WM *WN * 32)
tma_kernel(Params prm, const __grid_constant__ CUtensorMap mapA,
           const __grid_constant__ CUtensorMap mapB, int m, int n, int k,
           uint8_t *__restrict__ Rp, int group_m) {
  constexpr int H = BK / 32, TM = BM / WM / 16, TN = BN / WN / 8;
  constexpr int SA = BM * BK, SB = BN * BK;
  const int l = blockIdx.z;
  const uint32_t p = prm.p[l];
  const int gm = gridDim.x, gn = gridDim.y;
  const int lin = blockIdx.x + blockIdx.y * gm;
  const int g = lin / (group_m * gn), rem = lin % (group_m * gn);
  const int width = min(gm - g * group_m, group_m);
  const int m0 = (g * group_m + rem % width) * BM, n0 = rem / width * BN;
  extern __shared__ __align__(1024) int8_t smem[];
  int8_t *sA = smem, *sB = smem + Stages * SA;
  auto *bar = reinterpret_cast<uint64_t *>(smem + Stages * (SA + SB));
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int wm = warp / WN, wn = warp % WN;
  auto sm = [](const void *x) { return uint32_t(__cvta_generic_to_shared(x)); };
  if (tid == 0) {
    for (int i = 0; i < Stages; ++i)
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" : : "r"(sm(bar + i)));
    asm volatile("fence.mbarrier_init.release.cluster;");
  }
  __syncthreads();
  auto tma = [&](int8_t *dst, const CUtensorMap &map, int c0, int c1, int stage) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::"
                 "complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                 : : "r"(sm(dst)), "l"(&map), "r"(c0), "r"(c1), "r"(sm(bar + stage))
                 : "memory");
  };
  auto issue = [&](int stage, int kt) {
    if (tid)
      return;
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                 : : "r"(sm(bar + stage)), "r"(SA + SB) : "memory");
    tma(sA + stage * SA, mapA, kt * BK, l * m + m0, stage);
    tma(sB + stage * SB, mapB, kt * BK, l * n + n0, stage);
  };
  auto wait = [&](int stage, int phase) {
    int ok;
    do
      asm volatile("{ .reg .pred P; mbarrier.try_wait.parity.shared::cta.b64 P, "
                   "[%1], %2; selp.b32 %0, 1, 0, P; }"
                   : "=r"(ok) : "r"(sm(bar + stage)), "r"(phase) : "memory");
    while (!ok);
  };
  auto off = [](int r, int c) {
    return r * BK + (c ^ (BK == 64 ? ((r >> 1) & 3) << 4 : (r & 7) << 4));
  };
  int oa[H][TM], ob[H][TN / 2];
#pragma unroll
  for (int h = 0; h < H; ++h) {
#pragma unroll
    for (int i = 0; i < TM; ++i)
      oa[h][i] = off(wm * TM * 16 + i * 16 + (lane & 15), h * 32 + (lane >> 4) * 16);
#pragma unroll
    for (int j = 0; j < TN / 2; ++j)
      ob[h][j] = off(wn * TN * 8 + j * 16 + (lane >> 4) * 8 + (lane & 7),
                     h * 32 + ((lane >> 3) & 1) * 16);
  }
  auto load = [&](int stage, int h, uint32_t (&a)[TM][4], uint32_t (&b)[TN][2]) {
#pragma unroll
    for (int i = 0; i < TM; ++i)
      ldm4(a[i], sA + stage * SA + oa[h][i]);
#pragma unroll
    for (int j = 0; j < TN / 2; ++j) {
      uint32_t r[4];
      ldm4(r, sB + stage * SB + ob[h][j]);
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
  const int tiles = (k + BK - 1) / BK;
  for (int i = 0; i < min(Stages - 1, tiles); ++i)
    issue(i, i);
  uint32_t fa[2][TM][4], fb[2][TN][2];
  int stage = 0, phase = 0;
  wait(0, 0);
  load(0, 0, fa[0], fb[0]);
  if constexpr (Mode == 2)
    load(0, 1, fa[1], fb[1]);
  for (int kt = 0; kt < tiles; ++kt) {
    if (Mode == 0 && kt + Stages - 1 < tiles)
      issue(stage ? stage - 1 : Stages - 1, kt + Stages - 1);
    int next = stage + 1 == Stages ? 0 : stage + 1;
    if (Mode && next == Stages - 1)
      next = 0; // the last stage was never filled
#pragma unroll
    for (int h = 0; h < H; ++h) {
      if (h + 1 < H) {
        if constexpr (Mode != 2)
          load(stage, h + 1, fa[(h + 1) & 1], fb[(h + 1) & 1]);
      } else if (kt + 1 < tiles) {
        if constexpr (Mode == 0) {
          if (next == 0)
            phase ^= 1;
          wait(next, phase);
          __syncthreads();
        }
        if constexpr (Mode != 2)
          load(next, 0, fa[0], fb[0]);
      }
      compute(fa[h & 1], fb[h & 1]);
    }
    stage = next;
  }
  const bool full = m0 + BM <= m && n0 + BN <= n;
  if (Ep && full) {
    __syncthreads();
    // SMEM columns of BM bytes; smem holds at least BM * BN bytes.
    static_assert(Stages * (SA + SB) >= BM * BN);
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
      for (int j = 0; j < TN; ++j)
#pragma unroll
        for (int c = 0; c < 4; ++c)
          smem[(wn * TN * 8 + j * 8 + 2 * (lane & 3) + (c & 1)) * BM +
               wm * TM * 16 + i * 16 + (lane >> 2) + (c >> 1) * 8] =
              int8_t(reduce_acc(acc[i][j][c], p));
    __syncthreads();
    for (int v = tid; v < BM * BN / 16; v += WM * WN * 32) {
      int q = v / (BM / 16), r = v % (BM / 16) * 16;
      uint8_t *dst = Rp + (int64_t(l) * n + n0 + q) * m + m0 + r;
      *reinterpret_cast<uint4 *>(dst) =
          *reinterpret_cast<const uint4 *>(smem + q * BM + r);
    }
    return;
  }
#pragma unroll
  for (int i = 0; i < TM; ++i)
#pragma unroll
    for (int j = 0; j < TN; ++j)
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        int r = m0 + wm * TM * 16 + i * 16 + (lane >> 2) + (c >> 1) * 8;
        int q = n0 + wn * TN * 8 + j * 8 + 2 * (lane & 3) + (c & 1);
        if (r < m && q < n)
          Rp[r + (int64_t(l) * n + q) * m] = uint8_t(reduce_acc(acc[i][j][c], p));
      }
}
static CUtensorMap plane_map(const int8_t *data, int64_t rows, int64_t k, int bk,
                             int box_rows) {
  CUtensorMap map;
  cuuint64_t dim[2] = {cuuint64_t(k), cuuint64_t(rows)}, stride[1] = {cuuint64_t(k)};
  cuuint32_t box[2] = {cuuint32_t(bk), cuuint32_t(box_rows)}, step[2] = {1, 1};
  OK(cuTensorMapEncodeTiled(
      &map, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<int8_t *>(data), dim,
      stride, box, step, CU_TENSOR_MAP_INTERLEAVE_NONE,
      bk == 64 ? CU_TENSOR_MAP_SWIZZLE_64B : CU_TENSOR_MAP_SWIZZLE_128B,
      CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
  return map;
}

template <int TM, int TN>
using Cutlass = cutlass::gemm::device::GemmBatched<
    int8_t, cutlass::layout::RowMajor, int8_t, cutlass::layout::ColumnMajor,
    int32_t, cutlass::layout::ColumnMajor, int32_t,
    cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
    cutlass::gemm::GemmShape<TM, TN, 64>, cutlass::gemm::GemmShape<64, 64, 64>,
    cutlass::gemm::GemmShape<16, 8, 32>,
    cutlass::epilogue::thread::LinearCombination<int32_t, 4, int32_t, int32_t>,
    cutlass::gemm::threadblock::GemmBatchedIdentityThreadblockSwizzle,
    TM * TN == 128 * 128 ? 3 : 2>;

struct Meter { // samples clock and power every 5 ms while running
  nvmlDevice_t dev;
  std::atomic<bool> stop{false};
  std::vector<unsigned> mhz, mw;
  std::thread t;
  explicit Meter(nvmlDevice_t d) : dev(d) {
    t = std::thread([this] {
      while (!stop) {
        unsigned c = 0, w = 0;
        nvmlDeviceGetClockInfo(dev, NVML_CLOCK_SM, &c);
        nvmlDeviceGetPowerUsage(dev, &w);
        mhz.push_back(c), mw.push_back(w);
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
      }
    });
  }
  std::pair<double, double> finish() { // medians of the second half
    stop = true;
    t.join();
    auto med = [](std::vector<unsigned> v) {
      v.erase(v.begin(), v.begin() + long(v.size() / 2));
      std::sort(v.begin(), v.end());
      return double(v[v.size() / 2]);
    };
    return {med(mhz), med(mw) / 1000};
  }
};

int main(int argc, char **argv) {
  const int64_t N = argc > 1 ? atoll(argv[1]) : 8192;
  const double seconds = argc > 2 ? atof(argv[2]) : 0.8;
  const std::string only = argc > 3 ? argv[3] : "";
  nvmlDevice_t dev;
  OK(nvmlInit_v2());
  OK(nvmlDeviceGetHandleByIndex_v2(0, &dev));
  int sms = 0;
  OK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
  const basis::Table &t = *find_basis(16);
  const int S = t.s;
  const size_t e = size_t(N * N);
  std::vector<double> h(e);
  double *X[2];
  int8_t *planes[2];
  BitBudget q = plan_bits(t, N);
  int32_t *ex;
  uint8_t *exact;
  uint32_t *u;
  OK(cudaMalloc(&ex, size_t(N) * 4));
  OK(cudaMalloc(&exact, size_t(N)));
  OK(cudaMalloc(&u, 64));
  std::mt19937_64 rng(181);
  std::uniform_real_distribution<double> dist(-1, 1);
  for (int w : {0, 1}) {
    for (auto &x : h)
      x = dist(rng);
    OK(cudaMalloc(&X[w], e * 8));
    OK(cudaMalloc(&planes[w], e * size_t(S)));
    OK(cudaMemcpy(X[w], h.data(), e * 8, cudaMemcpyHostToDevice));
    OK(sm120::scan_matrix(nullptr, w, N, N, X[w], N, w ? q.qb : q.qa,
                          {ex, exact, u, u + 8}));
    OK(w ? sm120::encode_matrix(nullptr, 1, t, N, N, X[w], N, ex, planes[w])
         : sm120::encode_matrix_a_rowmajor(nullptr, t, N, N, X[w], N, ex,
                                           planes[w]));
    OK(cudaDeviceSynchronize());
    OK(cudaFree(X[w]));
  }
  uint8_t *R0, *R;
  OK(cudaMalloc(&R0, e * size_t(S)));
  OK(cudaMalloc(&R, e * size_t(S)));
  int chunks[24];
  Params prm{};
  for (int l = 0; l < S; ++l) {
    chunks[l] = int(t.safe_k[l]) / 64 * 64;
    prm.p[l] = t.moduli[l];
  }
  auto production = [&](uint8_t *out) {
    OK(sm120::modgemm_tn_batched(nullptr, S, t.moduli, chunks, N, N, N,
                                 planes[0], planes[1], out, N));
  };
  production(R0);
  std::vector<uint8_t> h0(e * size_t(S)), h1(e * size_t(S));
  OK(cudaMemcpy(h0.data(), R0, h0.size(), cudaMemcpyDeviceToHost));
  const double ops = 2. * S * double(N) * double(N) * double(N);

  auto run = [&](const std::string &name, bool check,
                 const std::function<void()> &call) {
    if (!only.empty() && name.find(only) == std::string::npos)
      return;
    cudaEvent_t a, b;
    OK(cudaEventCreate(&a));
    OK(cudaEventCreate(&b));
    OK(cudaMemset(R, 0xff, e * size_t(S)));
    for (int i = 0; i < 3; ++i)
      call();
    OK(cudaDeviceSynchronize());
    Meter meter(dev);
    std::vector<double> tops;
    auto t0 = std::chrono::steady_clock::now();
    while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
               .count() < seconds) {
      OK(cudaEventRecord(a));
      call();
      OK(cudaEventRecord(b));
      OK(cudaEventSynchronize(b));
      float ms;
      OK(cudaEventElapsedTime(&ms, a, b));
      tops.push_back(ops / (ms * 1e9));
    }
    auto [mhz, watt] = meter.finish();
    tops.erase(tops.begin(), tops.begin() + long(tops.size() / 3)); // settle
    std::sort(tops.begin(), tops.end());
    double med = tops[tops.size() / 2];
    const char *verdict = "-";
    if (check) {
      OK(cudaMemcpy(h1.data(), R, h1.size(), cudaMemcpyDeviceToHost));
      verdict = std::memcmp(h0.data(), h1.data(), h0.size()) ? "WRONG" : "same";
    }
    printf("%-34s %7.1f TOPS [%6.1f %6.1f]  %4.0f MHz %5.0f W  util %4.1f%%  %s\n",
           name.c_str(), med, tops[tops.size() / 10],
           tops[tops.size() - 1 - tops.size() / 10], mhz, watt,
           100 * med * 1e12 / (2048. * sms * mhz * 1e6), verdict);
    fflush(stdout);
    OK(cudaEventDestroy(a));
    OK(cudaEventDestroy(b));
  };
#define PROBE(BM, BN, WM, WN, ST, SH, DB, G)                                   \
  run("probe " #BM "x" #BN " w" #WM "x" #WN " st" #ST                          \
      " swz" #SH " dbl" #DB " g" #G,                                           \
      true, [&] {                                                              \
        constexpr int smem = ST * (BM + BN) * 64;                              \
        OK(cudaFuncSetAttribute(probe_kernel<BM, BN, WM, WN, ST, SH, DB>,      \
                                cudaFuncAttributeMaxDynamicSharedMemorySize,   \
                                smem));                                        \
        probe_kernel<BM, BN, WM, WN, ST, SH, DB>                               \
            <<<dim3(unsigned(N / BM), unsigned(N / BN), unsigned(S)),          \
               WM * WN * 32, smem>>>(prm, N, N, N, planes[0], planes[1], R, G);      \
        OK(cudaGetLastError());                                                \
      })
#define TMA(BM, BN, WM, WN, BK, ST, EP, G, MODE)                               \
  run("tma " #BM "x" #BN "x" #BK " w" #WM "x" #WN " st" #ST " ep" #EP " g" #G   \
      " mode" #MODE,                                                           \
      MODE == 0, [&] {                                                         \
        constexpr int smem = ST * (BM + BN) * BK + ST * 8;                     \
        auto kern = tma_kernel<BM, BN, WM, WN, BK, ST, EP, MODE>;              \
        OK(cudaFuncSetAttribute(                                               \
            kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));         \
        static CUtensorMap ma = plane_map(planes[0], N * S, N, BK, BM),        \
                           mb = plane_map(planes[1], N * S, N, BK, BN);        \
        kern<<<dim3(unsigned(N / BM), unsigned(N / BN), unsigned(S)),          \
               WM * WN * 32, smem>>>(prm, ma, mb, int(N), int(N), int(N), R, G); \
        OK(cudaGetLastError());                                                \
      })
  printf("N=%lld\n", (long long)N);
  run("production", true, [&] { production(R); });
  PROBE(128, 128, 2, 4, 3, 0, 0, 8); // the production design
  PROBE(128, 128, 2, 4, 3, 1, 0, 8); // + conflict-free swizzle
  PROBE(128, 128, 2, 2, 3, 1, 1, 8); // CUTLASS-like warp tile
  PROBE(256, 128, 4, 2, 3, 1, 1, 4);
  PROBE(128, 256, 2, 4, 3, 1, 1, 8);
  TMA(128, 128, 2, 2, 64, 3, 0, 8, 0);
  TMA(256, 128, 4, 2, 64, 3, 0, 4, 0);
  TMA(256, 128, 4, 2, 64, 3, 1, 4, 0);
  TMA(256, 128, 4, 2, 64, 4, 1, 4, 0);
  TMA(128, 256, 2, 4, 64, 3, 1, 8, 0);
  TMA(256, 128, 4, 2, 128, 2, 0, 4, 0);
  TMA(256, 128, 4, 2, 128, 2, 1, 4, 0);
  TMA(256, 128, 4, 2, 128, 2, 1, 8, 0);
  TMA(256, 128, 4, 2, 64, 3, 1, 4, 1);
  TMA(256, 128, 4, 2, 64, 3, 1, 4, 2);
  if (N <= 4096 || only.find("cutlass") != std::string::npos) {
    int32_t *C;
    OK(cudaMalloc(&C, e * size_t(S) * 4));
    auto cut = [&](const char *name, auto op) {
      using Op = decltype(op);
      int n = int(N);
      typename Op::Arguments args({n, n, n}, {planes[0], n}, int64_t(e),
                                  {planes[1], n}, int64_t(e), {C, n},
                                  int64_t(e), {C, n}, int64_t(e), {1, 0}, S);
      OK(op.initialize(args));
      run(name, false, [&] { OK(op()); });
    };
    cut("cutlass batched 128x128", Cutlass<128, 128>{});
    cut("cutlass batched 256x128", Cutlass<256, 128>{});
    cut("cutlass batched 128x256", Cutlass<128, 256>{});
    OK(cudaFree(C));
  }
  run("production (again)", true, [&] { production(R); });
}
