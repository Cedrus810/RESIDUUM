#pragma once
// q-independent operand statistics (B-book Task 18, ProblemStats). One pass
// over the data supports every basis size: the planner never rescans.
//
// For a vector x (row of op(A) or column of op(B)) with unit u = 2^(emax-30):
//   l1  = sum ceil(|x_k| / u),   inf = max floor(|x_k| / u) in [2^30, 2^31),
// so |x|_1 <= l1 * u, |x|_1 >= max(l1 - len, inf) * u, |x|_inf >= inf * u.
// l1 < 2^63 for len < 2^31. No FP64 arithmetic anywhere.
// Rows are summed in chunks of kRowChunk elements, each in the unit of its own
// emax, and every chunk sum is then rounded up to a multiple of u. Rounding up a
// sum once gives at most what rounding up its terms gives, so both bounds hold.
#include "arithmetic/bounds/directed.h"
#include "arithmetic/crt/accumulate.h"
#include "arithmetic/quantize/quantize.h"
#include <algorithm>
#include <cmath>
#include <vector>
namespace residuum::dispatch {
constexpr int kNormBits = 30;
constexpr int kRowChunk = 64;

struct VecNorm {
  int32_t emax, lsb_min;
  uint64_t l1;
  uint32_t inf;
  uint32_t nonzero;
};

// Worst case over all nonzero vectors of one operand (plain data).
struct SideStats {
  uint32_t nonfinite; // any Inf/NaN: the other fields are then meaningless
  uint32_t nonzero;   // at least one nonzero vector
  int32_t need_bits;  // max(emax + 1 - lsb_min): all exact iff q >= need_bits
  int32_t emax;       // max emax
  uint32_t inf_min;   // min inf
  uint32_t pad;
  uint64_t l1_min;   // min over vectors of the |x|_1 lower bound, in units u
  uint64_t ratio;    // max of |x|_1 / |x|_inf, rounded up, unit 2^-32
  arith::Up l1_max;  // max of the |x|_1 upper bound, absolute
};

// Lower bound of S = |op(A)||op(B)| from INT8 products of truncated magnitudes,
// reduced to scalars. Window w magnifies by 2^(7w) and saturates:
//   d_w(x) = min(2^bits - 1, floor(|x| * 2^(bits - 1 - emax + 7w))),
//   S_ij >= (sum_k d_w(a_ik) d_w(b_kj)) * 2^(eA_i + eB_j + 2 - 2 bits - 14w),
// because truncation and saturation both only decrease a magnitude. The best
// window counts for each pair. It is kept as a one-byte code, i.e. rounded down
// to 1.f x 2^e with two bits of f:  S_ij >= G_ij * 2^(eA_i + eB_j + shift).
// Pairs with a zero vector are skipped (their bound is 0). G_ij == 0 proves
// nothing, so such a pair must be exact on both sides: need0_a / need0_b are the
// bits that takes.
constexpr int kMaxWindows = 3;
constexpr uint32_t kAllWindows = (1u << kMaxWindows) - 1;
struct ProductStats {
  uint32_t windows;         // bit w = window w was used, 0 = no information
  int32_t shift;            // unit of G
  int32_t need0_a, need0_b; // max need_bits over pairs with G_ij == 0
  uint64_t g_min;           // min nonzero G_ij, UINT64_MAX if there is none
  float ratio_a, ratio_b;   // max l1(A_i) / G_ij, max l1(B_j) / G_ij, rounded up
  uint64_t zero_pairs;      // pairs with G_ij == 0
};
// Outlier split (ADR-0012). With outliers > 0 every other statistic describes
// the dense parts, except that G bounds the full |A||B| from below.
constexpr int kOutliers = 4;       // at most this many per row / column (measured)
constexpr int kSplitBins = 256;    // binades below emax that can be separated
constexpr int32_t kNoSplit = 1 << 20; // gap that no accumulator can hold
struct SplitStats {
  int32_t outliers;     // 0 = no split
  int32_t gap_a, gap_b; // max emax(vector) - emax(dense part)
};
// Number of leading binades to remove, from counts per binade below emax (the
// last bin collects the rest): whole bins, at most t elements, never all.
RESIDUUM_HD int split_bins(const uint32_t *count, uint32_t nonzeros, int t) {
  uint32_t taken = 0;
  int d = 0;
  for (; d < kSplitBins - 1; ++d) {
    taken += count[d];
    if (taken > uint32_t(t) || taken >= nonzeros)
      break;
  }
  return d;
}
// Largest width whose sums fit uint32: K (2^bits - 1)^2 < 2^32, at most 7 (s8).
RESIDUUM_HD int product_bits(int64_t k) {
  int b = 7;
  while (b > 1 && k * ((1 << b) - 1) * ((1 << b) - 1) > int64_t(UINT32_MAX))
    --b;
  return b;
}
RESIDUUM_HD int32_t product_shift(int bits) {
  return 2 - 2 * bits - 14 * (kMaxWindows - 1) - 2;
}
RESIDUUM_HD uint8_t product_digit(uint64_t bits, int32_t emax, int width,
                                  int window) {
  auto [sm, e] = arith::decode(bits);
  uint64_t v = sm < 0 ? -sm : sm;
  const int r = emax + 1 - width - 7 * window - e; // floor(v / 2^r)
  const uint64_t top = (1u << width) - 1;
  if (!v || r >= 64)
    return 0;
  if (r <= 0) // v >= 1, so the shifted value saturates or is exact
    return uint8_t(-r >= width || (v << -r) > top || v > top ? top : v << -r);
  return uint8_t((v >> r) > top ? top : v >> r);
}
// Monotone code of sum * 2^(14 (kMaxWindows - 1 - window)); 0 only for 0. With
// at most 3 windows it is at most 1 + 4 (31 + 28) + 3 = 240.
RESIDUUM_HD uint8_t product_code(uint32_t sum, int window) {
  if (!sum)
    return 0;
  const int e = arith::width(sum) - 1;
  const uint32_t f = (e >= 2 ? sum >> (e - 2) : sum << (2 - e)) & 3;
  return uint8_t(1 + 4 * (e + 14 * (kMaxWindows - 1 - window)) + f);
}
RESIDUUM_HD uint64_t product_value(uint8_t code) { // G; code >= 1
  return uint64_t(4 + ((code - 1) & 3)) << ((code - 1) >> 2);
}

// Errors expected at sampled pairs (row i of op(A), column j of op(B)), with every vector
// scaled by 2^-emax. Rounding to a_i = 2^(emax + 1 - q)
// leaves errors uniform in +-2^(emax - q), so the quantization error of the pair has variance
//   (4^-qa |B_j|_2^2 + 4^-qb |A_i|_2^2) / 3.
// A native sum of K_ij nonzero products t_h in random order rounds K_ij partial sums, whose mean
// square is |t|_2^2 / 2, by u |partial| / sqrt(3) at most: variance u^2 K_ij |t|_2^2 / 6.
// Compared pair by pair: the largest errors of the two methods may sit at different elements, and
// a comparison of the maxima missed phi=4 at 4096. FP32 is enough.
constexpr int kSamples = 128; // rows and columns, at most
constexpr int kCsMinS = 10;
struct ErrorSample {
  uint32_t pairs;      // sampled pairs of nonzero vectors
  uint32_t unresolved; // those whose S_ij = (|A||B|)_ij is 0 or tiny: the sample tells nothing
  float noise_a, noise_b; // max |B_j|_2^2 / (K_ij |t|_2^2), max |A_i|_2^2 / (K_ij |t|_2^2)
  // Per-vector Cauchy-Schwarz variance terms scaled by 2^107, for basis size s in [kCsMinS..24].
  // NativeLevel holds under CS scaling iff cs_valid && (cs_a[s] + cs_b[s]) <= 1.
  uint32_t cs_valid;
  float cs_a[25], cs_b[25];
};
// The v-th of the sampled vectors out of count: groups of 4 neighbours (one DRAM sector),
// one group at a fixed pseudorandom place in each of 32 equal parts.
RESIDUUM_HD int64_t sample_vector(int64_t count, int v) {
  if (count <= kSamples)
    return v;
  const int64_t g = v / 4, groups = kSamples / 4, first = g * count / groups,
                room = ((g + 1) * count / groups - first) / 4;
  return first + int64_t((uint64_t(g + 1) * 0x9e3779b97f4a7c15ull >> 32) % uint64_t(room)) * 4 + v % 4;
}

struct ProblemStats {
  SideStats a, b;
  ProductStats product; // windows == 0 unless the planner asked for it
  SplitStats split;     // outliers == 0 unless the driver split the operands
  ErrorSample sample;   // pairs == 0 unless the driver took one
};

// Window to try first. ratio / K is the mean of |x| / |x|_inf, so 64 ratio / K is
// the mean digit of window 0. Below 4 most digits are lost to truncation and
// window 1 alone proves what windows 0 and 1 prove together; above it window 0 is
// at least as good (measured, experiments/2026-12-22_phi2_bound). This only
// orders the attempts, every bound stays valid.
inline int first_window(const SideStats &a, const SideStats &b, int64_t k) {
  const double mean = 64 * 0x1p-32 / double(k);
  return (mean * double(a.ratio)) * (mean * double(b.ratio)) < 4. * 4.;
}

struct Scaled {
  uint64_t floor, ceil;
};
RESIDUUM_HD Scaled norm_scale(uint64_t bits, int32_t emax) {
  auto [sm, e] = arith::decode(bits);
  uint64_t v = sm < 0 ? -sm : sm;
  int r = emax - kNormBits - e;
  if (!v || r <= 0)
    return {v << (v ? -r : 0), v << (v ? -r : 0)};
  if (r >= 64)
    return {0, 1};
  uint64_t f = v >> r;
  return {f, f + ((f << r) != v)};
}

// ceil(x / 2^d)
RESIDUUM_HD uint64_t shift_up(uint64_t x, int d) {
  if (d >= 64)
    return x != 0;
  const uint64_t q = x >> d;
  return q + ((q << d) != x);
}

RESIDUUM_HD SideStats side_zero() {
  return {0, 0, 0, INT32_MIN, UINT32_MAX, 0, UINT64_MAX, 0, {0, 0}};
}
RESIDUUM_HD void side_add(SideStats &s, const VecNorm &v, int64_t len) {
  if (!v.nonzero)
    return;
  int need = v.emax + 1 - v.lsb_min;
  uint64_t low = v.l1 > uint64_t(len) ? v.l1 - uint64_t(len) : 0;
  if (low < v.inf)
    low = v.inf;
  uint64_t rem = v.l1 % v.inf;
  uint64_t ratio =
      ((v.l1 / v.inf) << 32) + ((rem << 32) + v.inf - 1) / v.inf;
  arith::Up l1 = arith::up_make(v.l1, v.emax - kNormBits);
  s.nonzero = 1;
  s.need_bits = need > s.need_bits ? need : s.need_bits;
  s.emax = v.emax > s.emax ? v.emax : s.emax;
  s.inf_min = v.inf < s.inf_min ? v.inf : s.inf_min;
  s.l1_min = low < s.l1_min ? low : s.l1_min;
  s.ratio = ratio > s.ratio ? ratio : s.ratio;
  s.l1_max = arith::up_less(s.l1_max, l1) ? l1 : s.l1_max;
}
RESIDUUM_HD void side_merge(SideStats &s, const SideStats &o) {
  s.nonfinite |= o.nonfinite;
  s.nonzero |= o.nonzero;
  s.need_bits = o.need_bits > s.need_bits ? o.need_bits : s.need_bits;
  s.emax = o.emax > s.emax ? o.emax : s.emax;
  s.inf_min = o.inf_min < s.inf_min ? o.inf_min : s.inf_min;
  s.l1_min = o.l1_min < s.l1_min ? o.l1_min : s.l1_min;
  s.ratio = o.ratio > s.ratio ? o.ratio : s.ratio;
  s.l1_max = arith::up_less(s.l1_max, o.l1_max) ? o.l1_max : s.l1_max;
}

// Host specification of the GPU scan (tests compare the two field by field).
// which == 0: vectors are rows, 1: vectors are columns of column-major X.
inline SideStats side_stats_host(int which, int64_t rows, int64_t cols,
                                 const uint64_t *X, int64_t ld,
                                 std::vector<VecNorm> *norms = nullptr) {
  SideStats out = side_zero();
  int64_t count = which ? cols : rows, len = which ? rows : cols;
  for (int64_t v = 0; v < count; ++v) {
    auto at = [&](int64_t h) { return X[which ? h + v * ld : v + h * ld]; };
    arith::VecStats st{};
    bool bad = false;
    for (int64_t h = 0; h < len; ++h)
      if (arith::classify(at(h)) >= arith::FpClass::Inf)
        bad = true;
      else
        arith::stats_accumulate(st, at(h));
    out.nonfinite |= bad;
    if (bad) {
      if (norms)
        norms->push_back({});
      continue;
    }
    VecNorm n{st.emax, st.lsb_min, 0, 0, !st.all_zero};
    const int64_t chunk = which ? len : kRowChunk;
    for (int64_t h0 = 0; h0 < len && n.nonzero; h0 += chunk) {
      arith::VecStats part{};
      for (int64_t h = h0; h < std::min(len, h0 + chunk); ++h)
        arith::stats_accumulate(part, at(h));
      if (part.all_zero)
        continue;
      uint64_t sum = 0;
      for (int64_t h = h0; h < std::min(len, h0 + chunk); ++h) {
        sum += norm_scale(at(h), part.emax).ceil;
        n.inf = std::max(n.inf, uint32_t(norm_scale(at(h), n.emax).floor));
      }
      n.l1 += shift_up(sum, n.emax - part.emax);
    }
    side_add(out, n, len);
    if (norms)
      norms->push_back(n);
  }
  return out;
}
// Dense part of every vector: norms[v] is replaced, the result is the largest
// gap. An element x is an outlier iff top_exponent(x) > norms[v].emax.
inline int32_t split_host(int which, int64_t rows, int64_t cols,
                          const uint64_t *X, int64_t ld, int t,
                          std::vector<VecNorm> &norms, SideStats *side) {
  const int64_t len = which ? rows : cols;
  int32_t gap = 0;
  *side = side_zero();
  for (int64_t v = 0; v < int64_t(norms.size()); ++v) {
    VecNorm &n = norms[size_t(v)];
    auto at = [&](int64_t h) { return X[which ? h + v * ld : v + h * ld]; };
    auto zero = [](uint64_t b) { return !(b << 1); };
    uint32_t count[kSplitBins]{}, nonzeros = 0;
    for (int64_t h = 0; h < len; ++h)
      if (!zero(at(h))) {
        ++nonzeros;
        ++count[std::min(n.emax - arith::top_exponent(at(h)), kSplitBins - 1)];
      }
    if (!nonzeros)
      continue;
    int d = split_bins(count, nonzeros, t);
    while (d < kSplitBins - 1 && !count[d])
      ++d;
    gap = std::max(gap, d == kSplitBins - 1 ? kNoSplit : d);
    VecNorm r{n.emax - d, INT32_MAX, 0, 0, 1};
    for (int64_t h = 0; h < len; ++h) {
      const uint64_t x = at(h);
      if (zero(x) || arith::top_exponent(x) > r.emax)
        continue;
      arith::VecStats st{};
      arith::stats_accumulate(st, x);
      r.lsb_min = std::min(r.lsb_min, st.lsb_min);
      Scaled c = norm_scale(x, r.emax);
      r.l1 += c.ceil;
      r.inf = std::max(r.inf, uint32_t(c.floor));
    }
    if (d < kSplitBins - 1)
      side_add(*side, r, len);
    n = r;
  }
  return gap;
}
// All statistics of column-major op(A) (m x k) and op(B) (k x n), finite.
inline ProblemStats problem_stats_host(int64_t m, int64_t n, int64_t k,
                                       const uint64_t *A, const uint64_t *B,
                                       uint32_t windows = 1, int outliers = 0) {
  std::vector<VecNorm> na, nb;
  ProblemStats st{side_stats_host(0, m, k, A, m, &na),
                  side_stats_host(1, k, n, B, k, &nb), {}, {}};
  if (outliers) {
    st.split.outliers = outliers;
    st.split.gap_a = split_host(0, m, k, A, m, outliers, na, &st.a);
    st.split.gap_b = split_host(1, k, n, B, k, outliers, nb, &st.b);
    if (std::max(st.split.gap_a, st.split.gap_b) >= kNoSplit)
      return st;
  }
  ProductStats &p = st.product;
  const int width = product_bits(k);
  p = {windows, product_shift(width), 0, 0, UINT64_MAX, 0, 0, 0};
  auto up = [](uint64_t l1, uint64_t g) { // nearest quotient, then three steps up
    float r = float(double(l1) / double(g));
    for (int i = 0; i < 3; ++i) // the device multiplies by a rounded reciprocal
      r = std::nextafter(r, INFINITY);
    return r;
  };
  for (int64_t j = 0; j < n; ++j)
    for (int64_t i = 0; i < m; ++i) {
      const VecNorm &x = na[size_t(i)], &y = nb[size_t(j)];
      if (!x.nonzero || !y.nonzero)
        continue;
      uint8_t code = 0;
      for (int w = 0; w < kMaxWindows; ++w) {
        if (!(windows >> w & 1))
          continue;
        uint32_t sum = 0;
        for (int64_t h = 0; h < k; ++h)
          sum += uint32_t(product_digit(A[i + h * m], x.emax, width, w)) *
                 product_digit(B[h + j * k], y.emax, width, w);
        code = std::max(code, product_code(sum, w));
      }
      if (!code) {
        ++p.zero_pairs;
        p.need0_a = std::max(p.need0_a, x.emax + 1 - x.lsb_min);
        p.need0_b = std::max(p.need0_b, y.emax + 1 - y.lsb_min);
        continue;
      }
      const uint64_t g = product_value(code);
      p.g_min = std::min(p.g_min, g);
      p.ratio_a = std::max(p.ratio_a, up(x.l1, g));
      p.ratio_b = std::max(p.ratio_b, up(y.l1, g));
    }
  return st;
}
} // namespace residuum::dispatch
