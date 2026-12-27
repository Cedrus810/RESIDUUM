#include "scan_stats.h"
#include <algorithm>
namespace residuum::dispatch {
namespace {
using namespace residuum::arith;
constexpr int kThreads = 256;

// Rows of column-major X: a block holds 32 rows x kRowChunk columns in registers,
// so both passes cost one coalesced read. parts[c * rows + r] = chunk c of row r.
__global__ void __launch_bounds__(kThreads)
row_chunk_kernel(int64_t rows, int64_t cols, const uint64_t *__restrict__ X,
                 int64_t ld, VecNorm *__restrict__ parts,
                 SideStats *__restrict__ out) {
  constexpr int kEach = kRowChunk / (kThreads / 32);
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const unsigned strips = unsigned((rows + 31) / 32);
  const int64_t chunk = blockIdx.x / strips, c0 = chunk * kRowChunk;
  const int64_t r = int64_t(blockIdx.x % strips) * 32 + lane;
  __shared__ int32_t s_emax[8][32], s_lsb[8][32];
  __shared__ uint64_t s_l1[8][32];
  __shared__ uint32_t s_inf[8][32];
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
  if (emax != INT32_MIN)
#pragma unroll
    for (int i = 0; i < kEach; ++i) {
      const Scaled v = norm_scale(x[i], emax);
      l1 += v.ceil;
      inf = max(inf, uint32_t(v.floor));
    }
  s_l1[warp][lane] = l1;
  s_inf[warp][lane] = inf;
  __syncthreads();
  if (warp || r >= rows)
    return;
#pragma unroll
  for (int w = 1; w < 8; ++w) {
    l1 += s_l1[w][lane];
    inf = max(inf, s_inf[w][lane]);
  }
  parts[chunk * rows + r] = {emax, lsb, l1, inf, emax != INT32_MIN};
}
// `each` consecutive rows are one vector, see SideScan::pair; the chunks of both count.
__global__ void row_merge_kernel(int64_t rows, int64_t chunks, int each, int copies,
                                 const VecNorm *__restrict__ parts,
                                 VecNorm *__restrict__ norms) {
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
  for (int64_t c = 0; n.nonzero && c < chunks; ++c) {
    const VecNorm p = part(c);
    if (!p.nonzero)
      continue;
    const int d = n.emax - p.emax;
    n.l1 += shift_up(p.l1, d);
    n.inf = max(n.inf, d < 32 ? p.inf >> d : 0u);
  }
  if (!n.nonzero) {
    const VecStats empty{};
    n.emax = empty.emax, n.lsb_min = empty.lsb_min;
  }
  for (int i = 0; i < copies; ++i)
    norms[v * copies + i] = n;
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

  uint64_t l1 = 0;
  uint32_t inf = 0;
  if (!bad && !all.all_zero)
    for (int64_t h = tid; h < len; h += kThreads) {
      Scaled c = norm_scale(at(h), all.emax);
      l1 += c.ceil;
      inf = c.floor > inf ? uint32_t(c.floor) : inf;
    }
#pragma unroll
  for (int d = 16; d; d >>= 1) {
    l1 += __shfl_down_sync(~0u, l1, d);
    uint32_t o = __shfl_down_sync(~0u, inf, d);
    inf = o > inf ? o : inf;
  }
  __shared__ uint64_t s_l1[8];
  __shared__ uint32_t s_inf[8];
  if (!lane) {
    s_l1[warp] = l1;
    s_inf[warp] = inf;
  }
  __syncthreads();
  if (!tid) {
    VecNorm n{all.emax, all.lsb_min, 0, 0, !bad && !all.all_zero};
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      n.l1 += s_l1[w];
      n.inf = s_inf[w] > n.inf ? s_inf[w] : n.inf;
    }
    const int copies = second ? b.copies : a.copies;
    for (int i = 0; i < copies; ++i)
      norms[vec * copies + i] = n;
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
  if (!bad && !zero)
    for (int64_t h = lane; h < c.len; h += 32) {
      const Scaled s = norm_scale(x[h], emax);
      l1 += s.ceil;
      inf = s.floor > inf ? uint32_t(s.floor) : inf;
    }
#pragma unroll
  for (int d = 16; d; d >>= 1) {
    l1 += __shfl_down_sync(~0u, l1, d);
    const uint32_t o = __shfl_down_sync(~0u, inf, d);
    inf = o > inf ? o : inf;
  }
  if (lane)
    return;
  const VecNorm n{st.emax, st.lsb_min, l1, inf, !bad && !zero};
  for (int i = 0; i < c.copies; ++i)
    c.norms[vec * c.copies + i] = n;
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

int scan_sides(cudaStream_t s, const SideScan *sides, int count, VecNorm *parts) {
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
      c[columns++] = {x.rows, x.ld, X, x.norms, x.out, x.copies};
      continue;
    }
    const int64_t chunks = (x.cols + kRowChunk - 1) / kRowChunk;
    row_chunk_kernel<<<unsigned((x.rows + 31) / 32 * chunks), kThreads, 0, s>>>(
        x.rows, x.cols, X, x.ld, parts, x.out);
    const int64_t count = x.rows / each(x);
    row_merge_kernel<<<unsigned((count + kThreads - 1) / kThreads), kThreads, 0, s>>>(
        x.rows, chunks, each(x), x.copies, parts, x.norms);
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
} // namespace residuum::dispatch
