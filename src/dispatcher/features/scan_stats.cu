#include "scan_stats.h"
#include <algorithm>
namespace residuum::dispatch {
namespace {
using namespace residuum::arith;
constexpr int kThreads = 256;

__device__ __forceinline__ float pow2_neg2d(int d) {
  return d < 63 ? __uint_as_float(uint32_t(127 - 2 * d) << 23) : 0.0f;
}

// Rows of column-major X: a block holds 32 rows x kRowChunk columns in registers,
// so both passes cost one coalesced read. parts[c * rows + r] = chunk c of row r.
__global__ void __launch_bounds__(kThreads)
row_chunk_kernel(int64_t rows, int64_t cols, const uint64_t *__restrict__ X,
                 int64_t ld, VecNorm *__restrict__ parts,
                 SideStats *__restrict__ out, float *__restrict__ l2_parts) {
  constexpr int kEach = kRowChunk / (kThreads / 32);
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const unsigned strips = unsigned((rows + 31) / 32);
  const int64_t chunk = blockIdx.x / strips, c0 = chunk * kRowChunk;
  const int64_t r = int64_t(blockIdx.x % strips) * 32 + lane;
  __shared__ int32_t s_emax[8][32], s_lsb[8][32];
  __shared__ uint64_t s_l1[8][32];
  __shared__ uint32_t s_inf[8][32];
  __shared__ float s_s2[8][32];
  uint64_t x[kEach];
  VecStats st{};
  bool bad = false;
#pragma unroll
  for (int i = 0; i < kEach; ++i) {
    const int64_t c = c0 + warp + i * (kThreads / 32);
    x[i] = r < rows && c < cols ? X[r + c * ld] : 0;
    if (classify(x[i]) >= FpClass::Inf)
      bad = true, x[i] = 0;
    stats_accumulate(st, x[i]);
  }
  if (__any_sync(~0u, bad) && !lane)
    atomicOr(&out->nonfinite, 1u);
  s_emax[warp][lane] = st.all_zero ? INT32_MIN : st.emax;
  s_lsb[warp][lane] = st.all_zero ? INT32_MAX : st.lsb_min;
  __syncthreads();
  int32_t emax = INT32_MIN, lsb = INT32_MAX;
#pragma unroll
  for (int w = 0; w < 8; ++w) {
    emax = max(emax, s_emax[w][lane]);
    lsb = min(lsb, s_lsb[w][lane]);
  }
  uint64_t l1 = 0;
  uint32_t inf = 0;
  float s2 = 0.0f;
  if (emax != INT32_MIN)
#pragma unroll
    for (int i = 0; i < kEach; ++i) {
      const Scaled v = norm_scale(x[i], emax);
      l1 += v.ceil;
      inf = max(inf, uint32_t(v.floor));
      if (l2_parts) {
        const float vf = float(v.floor);
        s2 = fmaf(vf, vf, s2);
      }
    }
  s_l1[warp][lane] = l1;
  s_inf[warp][lane] = inf;
  if (l2_parts)
    s_s2[warp][lane] = s2;
  __syncthreads();
  if (warp || r >= rows)
    return;
#pragma unroll
  for (int w = 1; w < 8; ++w) {
    l1 += s_l1[w][lane];
    inf = max(inf, s_inf[w][lane]);
    if (l2_parts)
      s2 += s_s2[w][lane];
  }
  parts[chunk * rows + r] = {emax, lsb, l1, inf, emax != INT32_MIN};
  if (l2_parts)
    l2_parts[chunk * rows + r] = s2 * 0x1p-60f;
}
// `each` consecutive rows are one vector, see SideScan::pair; the chunks of both count.
__global__ void row_merge_kernel(int64_t rows, int64_t chunks, int each, int copies,
                                 const VecNorm *__restrict__ parts,
                                 VecNorm *__restrict__ norms,
                                 const float *__restrict__ l2_parts,
                                 float *__restrict__ l2_sq) {
  const int64_t v = int64_t(blockIdx.x) * kThreads + threadIdx.x, r = v * each;
  if (r >= rows)
    return;
  chunks *= each;
  auto part = [&](int64_t c) { return parts[c / each * rows + r + c % each]; };
  VecNorm n{INT32_MIN, INT32_MAX, 0, 0, 0};
  for (int64_t c = 0; c < chunks; ++c) {
    const VecNorm p = part(c);
    if (!p.nonzero)
      continue;
    n.emax = max(n.emax, p.emax);
    n.lsb_min = min(n.lsb_min, p.lsb_min);
    n.nonzero = 1;
  }
  float s2 = 0.0f;
  for (int64_t c = 0; n.nonzero && c < chunks; ++c) {
    const VecNorm p = part(c);
    if (!p.nonzero)
      continue;
    const int d = n.emax - p.emax;
    n.l1 += shift_up(p.l1, d);
    n.inf = max(n.inf, d < 32 ? p.inf >> d : 0u);
    if (l2_sq && l2_parts)
      s2 += l2_parts[c / each * rows + r + c % each] * pow2_neg2d(d);
  }
  if (!n.nonzero) {
    const VecStats empty{};
    n.emax = empty.emax, n.lsb_min = empty.lsb_min;
  }
  for (int i = 0; i < copies; ++i) {
    norms[v * copies + i] = n;
    if (l2_sq)
      l2_sq[v * copies + i] = s2;
  }
}

// Columns, one block each: exponent range first, then the two norms.
// Keeping the column in registers instead of reading it twice is slower (RTX 5090, 864
// columns of 2176: 16.4 against 14.3 us).
// Two operands: the first `columns` blocks belong to a.
struct Columns {
  int64_t len, ld;
  const uint64_t *X;
  VecNorm *norms;
  SideStats *out;
  int copies;
  float *l2_sq;
};
__global__ void norm_kernel(unsigned columns, Columns a, Columns b) {
  const bool second = blockIdx.x >= columns;
  const int64_t vec = second ? blockIdx.x - columns : blockIdx.x;
  const int64_t len = second ? b.len : a.len, ld = second ? b.ld : a.ld;
  const uint64_t *__restrict__ X = second ? b.X : a.X;
  VecNorm *__restrict__ norms = second ? b.norms : a.norms;
  SideStats *__restrict__ out = second ? b.out : a.out;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  auto at = [&](int64_t h) { return X[h + vec * ld]; };

  VecStats st{};
  int bad = 0;
  for (int64_t h = tid; h < len; h += kThreads) {
    uint64_t b = at(h);
    if (classify(b) >= FpClass::Inf)
      bad = 1;
    else
      stats_accumulate(st, b);
  }
#pragma unroll
  for (int d = 16; d; d >>= 1) {
    VecStats o;
    o.emax = __shfl_down_sync(~0u, st.emax, d);
    o.lsb_min = __shfl_down_sync(~0u, st.lsb_min, d);
    o.all_zero = __shfl_down_sync(~0u, int(st.all_zero), d) != 0;
    st = stats_merge(st, o);
  }
  bad = __any_sync(~0u, bad);
  __shared__ int32_t s_emax[8], s_lsb[8], s_zero[8], s_bad[8];
  if (!lane) {
    s_emax[warp] = st.emax;
    s_lsb[warp] = st.lsb_min;
    s_zero[warp] = st.all_zero;
    s_bad[warp] = bad;
  }
  __syncthreads();
  VecStats all{};
  bad = 0;
#pragma unroll
  for (int w = 0; w < 8; ++w) {
    all = stats_merge(all, VecStats{s_emax[w], s_lsb[w], s_zero[w] != 0});
    bad |= s_bad[w];
  }

  float *__restrict__ l2_sq = second ? b.l2_sq : a.l2_sq;
  uint64_t l1 = 0;
  uint32_t inf = 0;
  float s2 = 0.0f;
  if (!bad && !all.all_zero)
    for (int64_t h = tid; h < len; h += kThreads) {
      Scaled c = norm_scale(at(h), all.emax);
      l1 += c.ceil;
      inf = c.floor > inf ? uint32_t(c.floor) : inf;
      if (l2_sq) {
        const float vf = float(c.floor);
        s2 = fmaf(vf, vf, s2);
      }
    }
#pragma unroll
  for (int d = 16; d; d >>= 1) {
    l1 += __shfl_down_sync(~0u, l1, d);
    uint32_t o = __shfl_down_sync(~0u, inf, d);
    inf = o > inf ? o : inf;
    if (l2_sq)
      s2 += __shfl_down_sync(~0u, s2, d);
  }
  __shared__ uint64_t s_l1[8];
  __shared__ uint32_t s_inf[8];
  __shared__ float s_s2[8];
  if (!lane) {
    s_l1[warp] = l1;
    s_inf[warp] = inf;
    s_s2[warp] = s2;
  }
  __syncthreads();
  if (!tid) {
    VecNorm n{all.emax, all.lsb_min, 0, 0, !bad && !all.all_zero};
    float tot_s2 = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      n.l1 += s_l1[w];
      n.inf = s_inf[w] > n.inf ? s_inf[w] : n.inf;
      tot_s2 += s_s2[w];
    }
    const int copies = second ? b.copies : a.copies;
    for (int i = 0; i < copies; ++i) {
      norms[vec * copies + i] = n;
      if (l2_sq)
        l2_sq[vec * copies + i] = tot_s2 * 0x1p-60f;
    }
    if (bad)
      atomicOr(&out->nonfinite, 1u);
  }
}

// The same for vectors of at most kThreads elements, for which a block would leave threads
// idle: one warp each. The first `columns` vectors belong to a.
__global__ void short_norm_kernel(int64_t columns, int64_t total, Columns a, Columns b) {
  const int lane = threadIdx.x & 31;
  const int64_t v = int64_t(blockIdx.x) * (kThreads / 32) + (threadIdx.x >> 5);
  if (v >= total)
    return;
  const Columns &c = v >= columns ? b : a;
  const int64_t vec = v >= columns ? v - columns : v;
  const uint64_t *x = c.X + vec * c.ld;
  VecStats st{};
  bool bad = false;
  for (int64_t h = lane; h < c.len; h += 32)
    if (classify(x[h]) >= FpClass::Inf)
      bad = true;
    else
      stats_accumulate(st, x[h]);
#pragma unroll
  for (int d = 16; d; d >>= 1) {
    VecStats o;
    o.emax = __shfl_down_sync(~0u, st.emax, d);
    o.lsb_min = __shfl_down_sync(~0u, st.lsb_min, d);
    o.all_zero = __shfl_down_sync(~0u, int(st.all_zero), d) != 0;
    st = stats_merge(st, o);
  }
  bad = __any_sync(~0u, bad);
  const int emax = __shfl_sync(~0u, st.emax, 0);
  const bool zero = __shfl_sync(~0u, int(st.all_zero), 0) != 0;
  uint64_t l1 = 0;
  uint32_t inf = 0;
  float s2 = 0.0f;
  if (!bad && !zero)
    for (int64_t h = lane; h < c.len; h += 32) {
      const Scaled s = norm_scale(x[h], emax);
      l1 += s.ceil;
      inf = s.floor > inf ? uint32_t(s.floor) : inf;
      if (c.l2_sq) {
        const float vf = float(s.floor);
        s2 = fmaf(vf, vf, s2);
      }
    }
#pragma unroll
  for (int d = 16; d; d >>= 1) {
    l1 += __shfl_down_sync(~0u, l1, d);
    const uint32_t o = __shfl_down_sync(~0u, inf, d);
    inf = o > inf ? o : inf;
    if (c.l2_sq)
      s2 += __shfl_down_sync(~0u, s2, d);
  }
  if (lane)
    return;
  const VecNorm n{st.emax, st.lsb_min, l1, inf, !bad && !zero};
  for (int i = 0; i < c.copies; ++i) {
    c.norms[vec * c.copies + i] = n;
    if (c.l2_sq)
      c.l2_sq[vec * c.copies + i] = s2 * 0x1p-60f;
  }
  if (bad)
    atomicOr(&c.out->nonfinite, 1u);
}

// Block 0: a, block 1: b. outliers: set by block 0 unless null.
struct Vectors {
  int64_t count, len;
  const VecNorm *norms;
  SideStats *out;
};
__global__ void reduce_kernel(Vectors a, Vectors b, int32_t *outliers) {
  const bool second = blockIdx.x;
  const int64_t count = second ? b.count : a.count, len = second ? b.len : a.len;
  const VecNorm *__restrict__ norms = second ? b.norms : a.norms;
  SideStats *__restrict__ out = second ? b.out : a.out;
  __shared__ SideStats sh[kThreads];
  const int tid = threadIdx.x;
  SideStats mine = side_zero();
  for (int64_t i = tid; i < count; i += kThreads)
    side_add(mine, norms[i], len);
  sh[tid] = mine;
  __syncthreads();
  for (int stride = kThreads / 2; stride; stride >>= 1) {
    if (tid < stride)
      side_merge(sh[tid], sh[tid + stride]);
    __syncthreads();
  }
  if (!tid) {
    SideStats r = sh[0];
    r.nonfinite = out->nonfinite; // a FixedPlan judges it only after the split
    *out = r;
    if (outliers && !second)
      *outliers = kOutliers;
  }
}

// Same layout as norm_kernel: binade histogram, then one pass that collects the
// outliers and the norms of the rest.
// The first `vectors` blocks belong to a.
__global__ void split_kernel(unsigned vectors, SideSplit a, SideSplit b) {
  const bool second = blockIdx.x >= vectors;
  const int64_t vec = second ? blockIdx.x - vectors : blockIdx.x;
  const int which = second ? b.all.which : a.all.which;
  const int64_t ld = second ? b.all.ld : a.all.ld;
  const int64_t len = second ? (which ? b.all.rows : b.all.cols) : which ? a.all.rows : a.all.cols;
  const auto *__restrict__ X = reinterpret_cast<const uint64_t *>(second ? b.all.X : a.all.X);
  const VecNorm *__restrict__ norms = second ? b.all.norms : a.all.norms;
  VecNorm *__restrict__ dense = second ? b.dense : a.dense;
  int32_t *__restrict__ index = second ? b.index : a.index;
  uint64_t *__restrict__ value = second ? b.value : a.value;
  int32_t *gap = second ? b.gap : a.gap;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const VecNorm full = norms[vec];
  if (!full.nonzero) {
    if (!tid)
      dense[vec] = full;
    if (tid < kOutliers)
      index[vec * kOutliers + tid] = -1;
    return;
  }
  auto at = [&](int64_t h) { return X[which ? h + vec * ld : vec + h * ld]; };
  __shared__ uint32_t count[kSplitBins], filled;
  __shared__ int s_bins;
  static_assert(kSplitBins == kThreads);
  count[tid] = 0;
  if (!tid)
    filled = 0;
  __syncthreads();
  for (int64_t h = tid; h < len; h += kThreads)
    if (const uint64_t x = at(h); x << 1)
      atomicAdd(&count[max(0, min(full.emax - top_exponent(x), kSplitBins - 1))], 1u); // < 0: Inf, NaN
  __syncthreads();
  if (!tid) {
    uint32_t nonzeros = 0;
    for (int d = 0; d < kSplitBins; ++d)
      nonzeros += count[d];
    int d = split_bins(count, nonzeros, kOutliers);
    while (d < kSplitBins - 1 && !count[d])
      ++d;
    s_bins = d;
  }
  __syncthreads();
  const int bins = s_bins, emax = full.emax - bins;
  int lsb = INT32_MAX;
  uint64_t l1 = 0;
  uint32_t inf = 0;
  for (int64_t h = tid; h < len; h += kThreads) {
    const uint64_t x = at(h);
    if (!(x << 1))
      continue;
    if (top_exponent(x) > emax) {
      const uint32_t slot = atomicAdd(&filled, 1u);
      if (slot < kOutliers) {
        index[vec * kOutliers + slot] = int32_t(h);
        value[vec * kOutliers + slot] = x;
      }
      continue;
    }
    VecStats st{};
    stats_accumulate(st, x);
    lsb = min(lsb, st.lsb_min);
    const Scaled c = norm_scale(x, emax);
    l1 += c.ceil;
    inf = c.floor > inf ? uint32_t(c.floor) : inf;
  }
#pragma unroll
  for (int d = 16; d; d >>= 1) {
    l1 += __shfl_down_sync(~0u, l1, d);
    lsb = min(lsb, __shfl_down_sync(~0u, lsb, d));
    const uint32_t o = __shfl_down_sync(~0u, inf, d);
    inf = o > inf ? o : inf;
  }
  __shared__ uint64_t s_l1[8];
  __shared__ int s_lsb[8];
  __shared__ uint32_t s_inf[8];
  if (!lane) {
    s_l1[warp] = l1;
    s_lsb[warp] = lsb;
    s_inf[warp] = inf;
  }
  __syncthreads();
  if (tid < kOutliers && uint32_t(tid) >= filled)
    index[vec * kOutliers + tid] = -1;
  if (!tid) {
    VecNorm r{emax, INT32_MAX, 0, 0, 1};
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      r.l1 += s_l1[w];
      r.lsb_min = min(r.lsb_min, s_lsb[w]);
      r.inf = s_inf[w] > r.inf ? s_inf[w] : r.inf;
    }
    if (bins == kSplitBins - 1) // emax is only an upper bound; never certified
      r.inf = r.inf ? r.inf : 1;
    dense[vec] = r;
    atomicMax(gap, bins == kSplitBins - 1 ? kNoSplit : bins);
  }
}

__global__ void exponent_kernel(int64_t count,
                                const VecNorm *__restrict__ norms, int q,
                                int32_t *__restrict__ exp, bool split) {
  int64_t i = int64_t(blockIdx.x) * kThreads + threadIdx.x;
  if (i >= count)
    return;
  if (split) {
    exp[i] = norms[i].nonzero ? norms[i].emax + 1 - q : 0;
    return;
  }
  bool exact;
  exp[i] = scale_exponent(
      VecStats{norms[i].emax, norms[i].lsb_min, !norms[i].nonzero}, q, &exact);
}

__global__ void exponent_pair_kernel(int64_t count_a, const VecNorm *__restrict__ norms_a, int qa,
                                     int32_t *__restrict__ exp_a, int64_t count_b,
                                     const VecNorm *__restrict__ norms_b, int qb,
                                     int32_t *__restrict__ exp_b, bool split) {
  int64_t idx = int64_t(blockIdx.x) * kThreads + threadIdx.x;
  const bool second = idx >= count_a;
  const int64_t i = second ? idx - count_a : idx;
  if (second && i >= count_b)
    return;
  const VecNorm n = second ? norms_b[i] : norms_a[i];
  const int q = second ? qb : qa;
  int32_t *dst = second ? exp_b : exp_a;
  if (split) {
    dst[i] = n.nonzero ? n.emax + 1 - q : 0;
    return;
  }
  bool exact;
  dst[i] = scale_exponent(VecStats{n.emax, n.lsb_min, !n.nonzero}, q, &exact);
}

__global__ void exponent_cs_pair_kernel(int64_t count_a, const VecNorm *__restrict__ norms_a,
                                        const float *__restrict__ l2_a, int32_t *__restrict__ exp_a,
                                        int64_t count_b, const VecNorm *__restrict__ norms_b,
                                        const float *__restrict__ l2_b, int32_t *__restrict__ exp_b,
                                        float log2_R) {
  const int64_t idx = int64_t(blockIdx.x) * kThreads + threadIdx.x;
  const bool second = idx >= count_a;
  const int64_t i = second ? idx - count_a : idx;
  if (second && i >= count_b)
    return;
  const VecNorm n = second ? norms_b[i] : norms_a[i];
  const float s2 = second ? l2_b[i] : l2_a[i];
  int32_t *dst = second ? exp_b : exp_a;
  if (!n.nonzero || !(s2 > 0.0f)) {
    dst[i] = 0;
    return;
  }
  const float need = float(n.emax) + 0.5f * __log2f(s2) - log2_R + 1e-4f;
  const int32_t a = int32_t(ceilf(need));
  const int32_t min_a = n.emax + 1 - 126;
  dst[i] = a < min_a ? min_a : a;
}

int each(const SideScan &x) { return x.pair ? 2 : 1; }
bool valid(const SideScan &x) {
  return (x.which | 1) == 1 && x.rows >= 1 && x.cols >= 1 && x.ld >= x.rows && x.X && x.norms &&
         x.out && x.rows <= int64_t(INT32_MAX) * each(x) && x.cols <= INT32_MAX &&
         (!x.pair || (!x.which && x.rows % 2 == 0)) && (x.copies == 1 || x.copies == 2);
}
int64_t vectors(const SideScan &x) { return (x.which ? x.cols : x.rows / each(x)) * x.copies; }
int64_t length(const SideScan &x) { return x.which ? x.rows : x.cols * each(x); }
int launched() { return cudaGetLastError() == cudaSuccess ? 0 : 2; }
} // namespace

int scan_sides(cudaStream_t s, const SideScan *sides, int count, VecNorm *parts, float *l2_parts) {
  if (!sides || count < 1 || count > 2)
    return 1;
  for (int i = 0; i < count; ++i)
    if (!valid(sides[i]) ||
        (!sides[i].which && (!parts || (sides[i].rows + 31) / 32 *
                                               ((sides[i].cols + kRowChunk - 1) / kRowChunk) >
                                           INT32_MAX)))
      return 1;
  Columns c[2]{};
  Vectors v[2]{};
  int64_t blocks[2]{};
  int columns = 0;
  for (int i = 0; i < count; ++i) {
    const SideScan &x = sides[i];
    const auto *X = reinterpret_cast<const uint64_t *>(x.X);
    v[i] = {vectors(x), length(x), x.norms, x.out};
    if (x.which) {
      blocks[columns] = x.cols;
      c[columns++] = {x.rows, x.ld, X, x.norms, x.out, x.copies, x.l2_sq};
      continue;
    }
    const int64_t chunks = (x.cols + kRowChunk - 1) / kRowChunk;
    float *lp = x.l2_sq ? l2_parts : nullptr;
    row_chunk_kernel<<<unsigned((x.rows + 31) / 32 * chunks), kThreads, 0, s>>>(
        x.rows, x.cols, X, x.ld, parts, x.out, lp);
    const int64_t count = x.rows / each(x);
    row_merge_kernel<<<unsigned((count + kThreads - 1) / kThreads), kThreads, 0, s>>>(
        x.rows, chunks, each(x), x.copies, parts, x.norms, lp, x.l2_sq);
  }
  if (columns && std::max(c[0].len, c[1].len) <= kThreads) {
    constexpr int kEach = kThreads / 32;
    const int64_t total = blocks[0] + blocks[1];
    short_norm_kernel<<<unsigned((total + kEach - 1) / kEach), kThreads, 0, s>>>(blocks[0], total, c[0], c[1]);
    columns = 0;
  }
  if (columns == 2 && blocks[0] + blocks[1] > INT32_MAX) {
    norm_kernel<<<unsigned(blocks[1]), kThreads, 0, s>>>(unsigned(blocks[1]), c[1], c[1]);
    columns = 1, blocks[1] = 0;
  }
  if (columns)
    norm_kernel<<<unsigned(blocks[0] + blocks[1]), kThreads, 0, s>>>(unsigned(blocks[0]), c[0], c[1]);
  reduce_kernel<<<unsigned(count), kThreads, 0, s>>>(v[0], v[1], nullptr);
  return launched();
}

int scan_side_stats(cudaStream_t s, int which, int64_t rows, int64_t cols,
                    const double *X, int64_t ld, VecNorm *norms,
                    SideStats *out, VecNorm *parts) {
  const SideScan x{which, rows, cols, X, ld, norms, out};
  if (!valid(x) || (!which && !parts))
    return 1;
  if (cudaMemsetAsync(out, 0, sizeof(*out), s) != cudaSuccess)
    return 2;
  return scan_sides(s, &x, 1, parts);
}

int vector_exponents(cudaStream_t s, int64_t count, const VecNorm *norms, int q,
                     int32_t *exp, bool split) {
  if (count < 1 || count > INT32_MAX || !norms || !exp || q < 1 || q > 127)
    return 1;
  exponent_kernel<<<unsigned((count + kThreads - 1) / kThreads), kThreads, 0,
                    s>>>(count, norms, q, exp, split);
  return cudaGetLastError() == cudaSuccess ? 0 : 2;
}

int vector_exponents_pair(cudaStream_t s, int64_t count_a, const VecNorm *norms_a, int qa,
                          int32_t *exp_a, int64_t count_b, const VecNorm *norms_b, int qb,
                          int32_t *exp_b, bool split) {
  if (count_a < 1 || count_a > INT32_MAX || count_b < 1 || count_b > INT32_MAX ||
      !norms_a || !norms_b || !exp_a || !exp_b || qa < 1 || qa > 127 || qb < 1 || qb > 127)
    return 1;
  const int64_t total = count_a + count_b;
  if ((total + kThreads - 1) / kThreads > INT32_MAX)
    return vector_exponents(s, count_a, norms_a, qa, exp_a, split) ||
           vector_exponents(s, count_b, norms_b, qb, exp_b, split);
  exponent_pair_kernel<<<unsigned((total + kThreads - 1) / kThreads), kThreads, 0, s>>>(
      count_a, norms_a, qa, exp_a, count_b, norms_b, qb, exp_b, split);
  return cudaGetLastError() == cudaSuccess ? 0 : 2;
}

int split_sides(cudaStream_t s, const SideSplit &a, const SideSplit &b, int32_t *outliers) {
  for (const SideSplit *x : {&a, &b})
    if (!valid(x->all) || x->all.pair || x->all.copies != 1 || !x->dense || !x->index || !x->value || !x->gap)
      return 1;
  const int64_t na = vectors(a.all), nb = vectors(b.all);
  if (!outliers || na + nb > UINT32_MAX)
    return 1;
  if (na + nb > INT32_MAX) {
    split_kernel<<<unsigned(na), kThreads, 0, s>>>(unsigned(na), a, a);
    split_kernel<<<unsigned(nb), kThreads, 0, s>>>(unsigned(nb), b, b);
  } else {
    split_kernel<<<unsigned(na + nb), kThreads, 0, s>>>(unsigned(na), a, b);
  }
  reduce_kernel<<<2, kThreads, 0, s>>>(Vectors{na, length(a.all), a.dense, a.all.out},
                                       Vectors{nb, length(b.all), b.dense, b.all.out}, outliers);
  return launched();
}

namespace {
struct CsPart {
  int32_t emax;
  float s2;
};
constexpr int kCsRowChunk = 128;

// Duplicate pow2_neg2d removed (moved above row_chunk_kernel).

__device__ __forceinline__ void cs_add(int32_t &emax, float &s2, uint64_t bits,
                                       uint32_t *nonfinite) {
  const uint64_t mag = bits & 0x7fffffffffffffffULL;
  int32_t e = int32_t(mag >> 52);
  uint32_t frac;
  if (__builtin_expect(uint32_t(e - 1) < 2046u, 1)) {
    frac = uint32_t((mag >> 29) & 0x7fffffu);
  } else {
    if (e == 2047) {
      if (nonfinite)
        *nonfinite = 1u;
      return;
    }
    if (!mag)
      return;
    const int lz = __clzll(mag) - 11;
    e = 1 - lz;
    frac = uint32_t(((mag << lz) >> 29) & 0x7fffffu);
  }
  if (e > emax) {
    s2 = s2 * pow2_neg2d(e - emax);
    emax = e;
    const float v = __uint_as_float(0x3f800000u | frac);
    s2 = fmaf(v, v, s2);
  } else {
    const int d = emax - e;
    if (d < 24) {
      const float v = __uint_as_float((uint32_t(127 - d) << 23) | frac);
      s2 = fmaf(v, v, s2);
    }
  }
}

__device__ __forceinline__ void cs_merge(int32_t &emax, float &s2, int32_t oe, float os) {
  if (os <= 0.0f)
    return;
  if (s2 <= 0.0f) {
    emax = oe;
    s2 = os;
    return;
  }
  if (oe > emax) {
    s2 = os + s2 * pow2_neg2d(oe - emax);
    emax = oe;
  } else {
    s2 += os * pow2_neg2d(emax - oe);
  }
}

__device__ __forceinline__ int32_t cs_exponent(int32_t emax, float s2, float log2_R) {
  if (s2 <= 0.0f)
    return 0;
  const float need = float(emax - 1023) + 0.5f * __log2f(s2) - log2_R;
  const int32_t a = int32_t(ceilf(need));
  const int32_t min_a = (emax - 1023) + 1 - 126;
  return a < min_a ? min_a : a;
}

__global__ void __launch_bounds__(kThreads)
cs_row_chunk_kernel(int64_t rows, int64_t cols, const uint64_t *__restrict__ X, int64_t ld,
                    CsPart *__restrict__ parts, uint32_t *nonfinite) {
  constexpr int kEach = kCsRowChunk / (kThreads / 32);
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const unsigned strips = unsigned((rows + 31) / 32);
  const int64_t chunk = blockIdx.x / strips, c0 = chunk * kCsRowChunk;
  const int64_t r = int64_t(blockIdx.x % strips) * 32 + lane;
  int32_t emax = -2000;
  float s2 = 0.0f;
  if (r < rows) {
#pragma unroll
    for (int i = 0; i < kEach; ++i) {
      const int64_t c = c0 + warp + i * (kThreads / 32);
      if (c < cols)
        cs_add(emax, s2, X[r + c * ld], nonfinite);
    }
  }
  __shared__ int32_t s_emax[8][32];
  __shared__ float s_s2[8][32];
  s_emax[warp][lane] = emax;
  s_s2[warp][lane] = s2;
  __syncthreads();
  if (warp || r >= rows)
    return;
#pragma unroll
  for (int w = 1; w < 8; ++w)
    cs_merge(emax, s2, s_emax[w][lane], s_s2[w][lane]);
  parts[chunk * rows + r] = {emax, s2};
}

__global__ void cs_row_merge_kernel(int64_t rows, int64_t chunks,
                                    const CsPart *__restrict__ parts, float log2_R,
                                    int32_t *__restrict__ exp) {
  const int64_t r = int64_t(blockIdx.x) * 64 + threadIdx.x;
  if (r >= rows)
    return;
  int32_t emax = -2000;
  float s2 = 0.0f;
  for (int64_t c = 0; c < chunks; ++c) {
    const CsPart p = parts[c * rows + r];
    cs_merge(emax, s2, p.emax, p.s2);
  }
  exp[r] = cs_exponent(emax, s2, log2_R);
}

__global__ void __launch_bounds__(kThreads)
cs_col_kernel(int64_t rows, int64_t ld, const uint64_t *__restrict__ X, float log2_R,
              int32_t *__restrict__ exp, uint32_t *nonfinite) {
  const int64_t vec = blockIdx.x;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const uint64_t *__restrict__ col = X + vec * ld;
  int32_t emax = -2000;
  float s2 = 0.0f;
  if (((reinterpret_cast<uintptr_t>(col) & 15) == 0) && (rows & 1) == 0) {
    const auto *col2 = reinterpret_cast<const ulonglong2 *>(col);
    const int64_t pairs = rows >> 1;
    for (int64_t h = tid; h < pairs; h += kThreads) {
      const ulonglong2 v = col2[h];
      cs_add(emax, s2, v.x, nonfinite);
      cs_add(emax, s2, v.y, nonfinite);
    }
  } else {
    for (int64_t h = tid; h < rows; h += kThreads)
      cs_add(emax, s2, col[h], nonfinite);
  }
#pragma unroll
  for (int d = 16; d; d >>= 1) {
    const int32_t oe = __shfl_down_sync(~0u, emax, d);
    const float os = __shfl_down_sync(~0u, s2, d);
    cs_merge(emax, s2, oe, os);
  }
  __shared__ int32_t s_emax[8];
  __shared__ float s_s2[8];
  if (!lane) {
    s_emax[warp] = emax;
    s_s2[warp] = s2;
  }
  __syncthreads();
  if (!tid) {
#pragma unroll
    for (int w = 1; w < 8; ++w)
      cs_merge(emax, s2, s_emax[w], s_s2[w]);
    exp[vec] = cs_exponent(emax, s2, log2_R);
  }
}

__global__ void cs_row_merge_norms_kernel(int64_t rows, int64_t chunks,
                                          const CsPart *__restrict__ parts,
                                          CsNorm *__restrict__ out_norms,
                                          uint32_t *__restrict__ nonzero) {
  const int64_t r = int64_t(blockIdx.x) * 64 + threadIdx.x;
  int32_t emax = -2000;
  float s2 = 0.0f;
  if (r < rows) {
    for (int64_t c = 0; c < chunks; ++c) {
      const CsPart p = parts[c * rows + r];
      cs_merge(emax, s2, p.emax, p.s2);
    }
    out_norms[r] = s2 > 0.0f ? CsNorm{emax - 1023, s2} : CsNorm{INT32_MIN, 0.0f};
  }
  if (__any_sync(~0u, r < rows && s2 > 0.0f) && !(threadIdx.x & 31))
    *nonzero = 1u;
}

__global__ void __launch_bounds__(kThreads)
cs_col_norms_kernel(int64_t rows, int64_t ld, const uint64_t *__restrict__ X,
                    CsNorm *__restrict__ out_norms, uint32_t *__restrict__ nonzero,
                    uint32_t *__restrict__ nonfinite) {
  const int64_t vec = blockIdx.x;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const uint64_t *__restrict__ col = X + vec * ld;
  int32_t emax = -2000;
  float s2 = 0.0f;
  if (((reinterpret_cast<uintptr_t>(col) & 15) == 0) && (rows & 1) == 0) {
    const auto *col2 = reinterpret_cast<const ulonglong2 *>(col);
    const int64_t pairs = rows >> 1;
    for (int64_t h = tid; h < pairs; h += kThreads) {
      const ulonglong2 v = col2[h];
      cs_add(emax, s2, v.x, nonfinite);
      cs_add(emax, s2, v.y, nonfinite);
    }
  } else {
    for (int64_t h = tid; h < rows; h += kThreads)
      cs_add(emax, s2, col[h], nonfinite);
  }
#pragma unroll
  for (int d = 16; d; d >>= 1) {
    const int32_t oe = __shfl_down_sync(~0u, emax, d);
    const float os = __shfl_down_sync(~0u, s2, d);
    cs_merge(emax, s2, oe, os);
  }
  __shared__ int32_t s_emax[8];
  __shared__ float s_s2[8];
  if (!lane) {
    s_emax[warp] = emax;
    s_s2[warp] = s2;
  }
  __syncthreads();
  if (!tid) {
#pragma unroll
    for (int w = 1; w < 8; ++w)
      cs_merge(emax, s2, s_emax[w], s_s2[w]);
    out_norms[vec] = s2 > 0.0f ? CsNorm{emax - 1023, s2} : CsNorm{INT32_MIN, 0.0f};
    if (s2 > 0.0f)
      *nonzero = 1u;
  }
}

__global__ void exponent_cs_norms_kernel(int64_t count_a, const CsNorm *__restrict__ cs_a,
                                         int32_t *__restrict__ exp_a, int64_t count_b,
                                         const CsNorm *__restrict__ cs_b,
                                         int32_t *__restrict__ exp_b, float log2_R) {
  const int64_t idx = int64_t(blockIdx.x) * kThreads + threadIdx.x;
  const bool second = idx >= count_a;
  const int64_t i = second ? idx - count_a : idx;
  if (second && i >= count_b)
    return;
  const CsNorm n = second ? cs_b[i] : cs_a[i];
  int32_t *dst = second ? exp_b : exp_a;
  if (!(n.s2 > 0.0f)) {
    dst[i] = 0;
    return;
  }
  const float need = float(n.emax) + 0.5f * __log2f(n.s2) - log2_R + 1e-4f;
  const int32_t a = int32_t(ceilf(need));
  const int32_t min_a = n.emax + 1 - 126;
  dst[i] = a < min_a ? min_a : a;
}
} // namespace

int scan_cs_norms(cudaStream_t s, int which, int64_t rows, int64_t cols, const double *X,
                  int64_t ld, CsNorm *out_norms, uint32_t *nonzero, uint32_t *nonfinite,
                  void *scratch) {
  if ((which | 1) != 1 || rows < 1 || cols < 1 || ld < rows || !X || !out_norms || !nonzero ||
      !nonfinite)
    return 1;
  const auto *Xu = reinterpret_cast<const uint64_t *>(X);
  if (which == 1) {
    if (cols > INT32_MAX)
      return 1;
    cs_col_norms_kernel<<<unsigned(cols), kThreads, 0, s>>>(rows, ld, Xu, out_norms, nonzero,
                                                            nonfinite);
    return launched();
  }
  const int64_t chunks = (cols + kCsRowChunk - 1) / kCsRowChunk;
  const int64_t blocks = (rows + 31) / 32 * chunks;
  if (!scratch || blocks > INT32_MAX || (rows + 63) / 64 > INT32_MAX)
    return 1;
  auto *parts = static_cast<CsPart *>(scratch);
  cs_row_chunk_kernel<<<unsigned(blocks), kThreads, 0, s>>>(rows, cols, Xu, ld, parts, nonfinite);
  cs_row_merge_norms_kernel<<<unsigned((rows + 63) / 64), 64, 0, s>>>(rows, chunks, parts,
                                                                      out_norms, nonzero);
  return launched();
}

int vector_exponents_cs_norms(cudaStream_t s, int64_t count_a, const CsNorm *cs_a, int32_t *exp_a,
                              int64_t count_b, const CsNorm *cs_b, int32_t *exp_b, float log2_R) {
  if (count_a < 1 || count_b < 1 || count_a + count_b > int64_t(INT32_MAX) * kThreads || !cs_a ||
      !exp_a || !cs_b || !exp_b)
    return 1;
  exponent_cs_norms_kernel<<<unsigned((count_a + count_b + kThreads - 1) / kThreads), kThreads, 0,
                             s>>>(count_a, cs_a, exp_a, count_b, cs_b, exp_b, log2_R);
  return launched();
}

int vector_exponents_cs_pair(cudaStream_t s, int64_t count_a, const VecNorm *norms_a,
                             const float *l2_a, int32_t *exp_a, int64_t count_b,
                             const VecNorm *norms_b, const float *l2_b, int32_t *exp_b,
                             float log2_R) {
  if (count_a < 1 || count_b < 1 || count_a + count_b > int64_t(INT32_MAX) * kThreads ||
      !norms_a || !l2_a || !exp_a || !norms_b || !l2_b || !exp_b)
    return 1;
  exponent_cs_pair_kernel<<<unsigned((count_a + count_b + kThreads - 1) / kThreads), kThreads, 0, s>>>(
      count_a, norms_a, l2_a, exp_a, count_b, norms_b, l2_b, exp_b, log2_R);
  return launched();
}

int64_t cs_scratch_bytes(int64_t rows, int64_t cols) {
  return rows * ((cols + kCsRowChunk - 1) / kCsRowChunk) * int64_t(sizeof(CsPart));
}

int scan_exponents_cs(cudaStream_t s, int which, int64_t rows, int64_t cols,
                      const double *X, int64_t ld, float log2_R, int32_t *exp,
                      void *scratch, uint32_t *nonfinite) {
  if ((which | 1) != 1 || rows < 1 || cols < 1 || ld < rows || !X || !exp)
    return 1;
  const auto *Xu = reinterpret_cast<const uint64_t *>(X);
  if (which == 1) {
    if (cols > INT32_MAX)
      return 1;
    cs_col_kernel<<<unsigned(cols), kThreads, 0, s>>>(rows, ld, Xu, log2_R, exp, nonfinite);
    return launched();
  }
  const int64_t chunks = (cols + kCsRowChunk - 1) / kCsRowChunk;
  const int64_t blocks = (rows + 31) / 32 * chunks;
  if (!scratch || blocks > INT32_MAX || (rows + 63) / 64 > INT32_MAX)
    return 1;
  auto *parts = static_cast<CsPart *>(scratch);
  cs_row_chunk_kernel<<<unsigned(blocks), kThreads, 0, s>>>(rows, cols, Xu, ld, parts, nonfinite);
  cs_row_merge_kernel<<<unsigned((rows + 63) / 64), 64, 0, s>>>(rows, chunks, parts, log2_R, exp);
  return launched();
}
} // namespace residuum::dispatch
