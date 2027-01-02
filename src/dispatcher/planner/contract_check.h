#pragma once
// The accuracy contract as a predicate on ProblemStats: the same code runs in
// the planner (host) and behind a FixedPlan (device).
#include "arithmetic/bounds/directed.h"
#include "arithmetic/crt/partial.h"
#include "arithmetic/rns/basis.h"
#include "dispatcher/features/stats.h"
#include "dispatcher/planner/contract.h"
#include <bit>
#include <cmath>
namespace residuum::dispatch {
// Conservative Cauchy-Schwarz L2 radius R_s so that ||quant(a)||_2 ||quant(b)||_2 < P/2
// with margin for FP32 L2 reduction and log2f rounding.
inline double cs_radius(int s, int64_t k) {
  const auto *t = arith::find_basis(s);
  if (!t || k < 1)
    return 0.0;
  double log2_p = 0.0;
  for (int l = 0; l < s; ++l)
    log2_p += std::log2(double(t->moduli[l]));
  return std::exp2(0.5 * (log2_p - 1.0)) * 0.998 - 0.5 * std::sqrt(double(k));
}
RESIDUUM_HD arith::Up up_from_float(float x) { // exact, x finite and >= 0
  const uint32_t b = std::bit_cast<uint32_t>(x), e = b >> 23;
  return arith::up_make((b & 0x7fffff) | (e ? 1u << 23 : 0), int32_t(e ? e : 1) - 150);
}
// Notation: eA_i = 2^(emax_i - qa) for an inexact row, 0 for an exact one.
// Every maximum below runs over all nonzero vectors, including exact ones, and
// maxima of different factors are taken independently: both only enlarge the
// left-hand side. Up arithmetic rounds up; tolerances are exact binary64.
// Zero vectors give bound_ij = 0 and never matter.
// ADR-0012 section 4, and outliers must be multiples of 2^a_i (q >= 53).
RESIDUUM_HD bool split_fits(const SplitStats &sp, int64_t k, int qa, int qb) {
  return qa >= 53 && qb >= 53 && sp.gap_a < kNoSplit && sp.gap_b < kNoSplit &&
         qa + qb + sp.gap_a + sp.gap_b + arith::width(uint64_t(2 * sp.outliers)) <= 253 &&
         qa + qb + arith::width(uint64_t(k)) <= 253;
}
// L with |sum_h X_ih Y_hj| <= L 2^(qa + qb) for all i, j: at most K, usually much less, because
// few elements are as large as the largest of their vector (Hoelder). With the scale of L2,
// |X_ih| <= |a_ih| / 2^a_i + 1/2, |Y_hj| <= 2^qb, and |A_i|_1 <= ratio_A |A_i|_inf:
//   sum_h |X_ih| |Y_hj| <= 2^qb (ratio_A 2^qa + K / 2) = 2^(qa + qb) (ratio_A + K / 2^(qa + 1)),
// and the same with the sides exchanged. If q is replaced by need_bits < q, every vector of the
// side is exact, nothing is rounded, and the bound holds with 2^need_bits. With an outlier
// split the statistics, and so L, are those of the dense parts, which is what the residues hold.
RESIDUUM_HD int64_t sum_length(const ProblemStats &st, int64_t k, int qa, int qb) {
  int64_t least = k;
  for (int side = 0; side < 2; ++side) {
    const uint64_t ratio = side ? st.b.ratio : st.a.ratio; // unit 2^-32
    const int q = (side ? qb : qa) + 1;
    const uint64_t rounding = q >= 63 ? 1 : (uint64_t(k) + (1ull << q) - 1) >> q;
    const uint64_t l = (ratio >> 32) + (uint32_t(ratio) != 0) + rounding;
    if (l < uint64_t(least))
      least = int64_t(l);
  }
  return least > 0 ? least : 1;
}
RESIDUUM_HD bool contract_check(const Contract &c, const ProblemStats &st,
                                int64_t k, int qa, int qb) {
  using namespace residuum::arith;
  const SideStats &a = st.a, &b = st.b;
  if (a.nonfinite || b.nonfinite || k < 1 || qa < 1 || qb < 1)
    return false;
  if (c.accuracy == Accuracy::FixedModuli)
    return true;
  bool exact_a = qa >= a.need_bits, exact_b = qb >= b.need_bits;
  if (!a.nonzero || !b.nonzero)
    return true; // the product is exactly 0
  const SplitStats &sp = st.split;
  if (sp.outliers) {
    if (c.accuracy != Accuracy::NativeCompat || !split_fits(sp, k, qa, qb))
      return false;
  } else if (exact_a && exact_b) {
    return true; // the bound is exactly 0
  }
  if (c.accuracy == Accuracy::NativeLevel) {
    // At every sampled pair, expected error no larger than native. An estimate: binary64.
    const ErrorSample &e = st.sample;
    if (!e.pairs || e.unresolved)
      return false;
    const auto quarter = [](int q) { // 4^-q, q <= 127
      return std::bit_cast<double>(uint64_t(1023 - 2 * q) << 52);
    };
    return (exact_a ? 0 : quarter(qa) * double(e.noise_a)) +
               (exact_b ? 0 : quarter(qb) * double(e.noise_b)) <=
           quarter(53) / 2;
  }
  const Up kk = up_make(uint64_t(k), 0), zero{0, 0};
  if (c.accuracy == Accuracy::NativeCompat) {
    // Divide bound_ij <= u S_ij by 2^(eA_i + eB_j), with w = shift:
    //   2^-qa l1B_j 2^-30 + 2^-qb l1A_i 2^-30 + K 2^-(qa+qb) <= u G_ij 2^w.
    const ProductStats &p = st.product;
    if (!p.windows || qa < p.need0_a || qb < p.need0_b ||
        (sp.outliers && p.zero_pairs))
      return false;
    if (p.g_min == UINT64_MAX)
      return true; // every pair left has a zero bound
    const int w = p.shift;
    Up lhs = exact_a ? zero : up_shift(up_from_float(p.ratio_b), -qa - kNormBits - w);
    if (!exact_b)
      lhs = up_add(lhs, up_shift(up_from_float(p.ratio_a), -qb - kNormBits - w));
    // K eA eB, plus 2t truncated products of less than 2^(a_i + b_j) each.
    const Up units = up_add(!exact_a && !exact_b ? kk : zero,
                            up_make(8 * uint64_t(sp.outliers), 0));
    lhs = up_add(lhs, up_shift(up_mul(units, up_recip(p.g_min)), -qa - qb - w));
    if (c.term)
      lhs = up_add(lhs, up_make(1, kPartialError));
    return !up_less(up_make(1, -53), lhs);
  }
  // eA_i / |A_i|_inf <= 2^(30 - qa) / inf_min, same for B.
  Up ra = exact_a ? zero : up_shift(up_recip(a.inf_min), kNormBits - qa);
  Up rb = exact_b ? zero : up_shift(up_recip(b.inf_min), kNormBits - qb);
  // bound_ij / (|A_i|_inf |B_j|_inf)
  //   <= ra * |B_j|_1/|B_j|_inf + rb * |A_i|_1/|A_i|_inf + K ra rb.
  if (c.accuracy == Accuracy::FastFp64) {
    Up lhs = up_add(up_add(up_mul(ra, up_make(b.ratio, -32)),
                           up_mul(rb, up_make(a.ratio, -32))),
                    up_mul(kk, up_mul(ra, rb)));
    // The binary64 1e-14 is below the decimal 1e-14.
    return !up_less(up_from_bits(std::bit_cast<uint64_t>(1e-14)), lhs);
  }
  if (c.accuracy != Accuracy::Bounded)
    return false;
  // Sufficient for bound <= atol + rtol * |A_i|_1 |B_j|_inf: either term alone
  // covers the bound. Relative part, eA_i / |A_i|_1 <= 2^(30 - qa) / l1_min:
  //   bound_ij / (|A_i|_1 |B_j|_inf) <= ra1 * ratio_B + rb + K ra1 rb.
  Up ra1 = exact_a ? zero : up_shift(up_recip(a.l1_min), kNormBits - qa);
  Up rel = up_add(up_add(up_mul(ra1, up_make(b.ratio, -32)), rb),
                  up_mul(kk, up_mul(ra1, rb)));
  if (!up_less(up_from_bits(std::bit_cast<uint64_t>(c.rtol)), rel))
    return true;
  Up ea = exact_a ? zero : up_make(1, a.emax - qa);
  Up eb = exact_b ? zero : up_make(1, b.emax - qb);
  Up abs = up_add(up_add(up_mul(ea, b.l1_max), up_mul(eb, a.l1_max)),
                  up_mul(kk, up_mul(ea, eb)));
  return !up_less(up_from_bits(std::bit_cast<uint64_t>(c.atol)), abs);
}
// The default contract for one element (ADR-0013), from the norms of its row and column
// and the code of G_ij (ProductStats): the inequality above without maxima over other
// pairs. kTrueZero: all terms of (|A||B|)_ij are 0, so the computed element is exactly 0.
// With outliers the caller has checked split_fits.
constexpr uint8_t kTrueZero = 255;
RESIDUUM_HD bool pair_holds(const VecNorm &a, const VecNorm &b, uint8_t code, int shift,
                            int64_t k, int outliers, int qa, int qb) {
  using namespace residuum::arith;
  if (!a.nonzero || !b.nonzero || code == kTrueZero)
    return true;
  const bool exact_a = qa >= a.emax + 1 - a.lsb_min, exact_b = qb >= b.emax + 1 - b.lsb_min;
  if (exact_a && exact_b && !outliers)
    return true;
  if (!code)
    return false;
  // Divided by 2^(eA_i + eB_j + shift).
  Up lhs = exact_a ? Up{0, 0} : up_make(b.l1, -qa - kNormBits - shift);
  if (!exact_b)
    lhs = up_add(lhs, up_make(a.l1, -qb - kNormBits - shift));
  lhs = up_add(lhs, up_make((!exact_a && !exact_b ? uint64_t(k) : 0) + 8 * uint64_t(outliers),
                            -qa - qb - shift));
  return !up_less(up_make(product_value(code), -53), lhs);
}
// Can the element be computed by a compensated dot product instead? Every product must be
// split into two binary64 without underflow, and nothing may overflow. Outliers reach
// gap binades above emax; their last bit is not below emax - 51.
RESIDUUM_HD bool pair_repairable(const VecNorm &a, const VecNorm &b, int64_t k,
                                 const SplitStats &sp) {
  auto low = [&](const VecNorm &v) {
    return sp.outliers && v.emax - 51 < v.lsb_min ? v.emax - 51 : v.lsb_min;
  };
  return low(a) + low(b) >= -1074 &&
         a.emax + b.emax + sp.gap_a + sp.gap_b + arith::width(uint64_t(k)) + 3 < 1023;
}
} // namespace residuum::dispatch
