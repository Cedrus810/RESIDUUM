#include "dispatcher/planner/planner.h"
#include "dispatcher/planner/contract_check.h"
#include "arithmetic/bounds/plan_bits.h"
#include "arithmetic/rns/generated/gaussian_tables.h"
#include "blas/gemm/layout.h"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <type_traits>
namespace residuum::dispatch {
using namespace residuum::arith;
namespace {
constexpr int kArch = 120, kMinS = 2;

KernelPlan native(RejectReason why) {
  KernelPlan p{};
  p.scheme = Scheme::Native;
  p.fallback_reason = why;
  return p;
}
bool valid(const ProblemDesc &d, const Contract &c) {
  auto tol = [](double x) { return std::isfinite(x) && x >= 0; };
  return d.m > 0 && d.n > 0 && d.k > 0 && (d.trans_a | 1) == 1 &&
         (d.trans_b | 1) == 1 && int(c.accuracy) >= 0 && int(c.accuracy) <= int(Accuracy::FixedModuli) &&
         (c.accuracy != Accuracy::Bounded || (tol(c.atol) && tol(c.rtol)));
}
// L3 budget for these statistics: 2 L 2^(qa + qb) < P with L = sum_length instead of K. L does
// not grow with the bits, so that of the smaller budget for K is safe for the result.
BitBudget budget(const basis::Table &t, int64_t k, const ProblemStats &st) {
  const BitBudget all = plan_bits(t, k);
  if (!all.ok)
    return all;
  const BitBudget more = plan_bits(t, sum_length(st, k, all.qa, all.qb));
  return {std::min(more.qa, 127), std::min(more.qb, 127), more.ok};
}
// Does the L3 budget of basis s prove the contract?
bool provable(int s, const ProblemDesc &d, const Contract &c,
              const ProblemStats &st) {
  const basis::Table *t = find_basis(s);
  if (!t || (c.accuracy == Accuracy::FixedModuli && s != c.moduli))
    return false;
  BitBudget q = budget(*t, d.k, st);
  return q.ok && contract_holds(c, st, d.k, q.qa, q.qb);
}
// Plan for a basis and bit budget already known to prove the contract.
KernelPlan build(int s, BitBudget q, int prepared, const ProblemDesc &d,
                 const Contract &c, const ProblemStats &st, int64_t repaired = -1) {
  const basis::Table &t = *find_basis(s);
  KernelPlan p{};
  p.scheme = Scheme::ModularCRT;
  p.arch = kArch;
  p.basis_s = s;
  p.tile_k = 64;
  p.stages = 3;
  p.modulus_group = s;
  p.qa = q.qa;
  p.qb = q.qb;
  p.sum_length = longest_sum(t, q.qa + q.qb, d.k);
  p.outliers = st.split.outliers;
  p.windows = st.product.windows;
  p.prepared = prepared;
  p.pairwise = repaired >= 0;
  p.repaired = std::max<int64_t>(repaired, 0);
  p.strassen = !p.outliers && !prepared && std::min({d.m, d.n, d.k}) >= kStrassenMin;
  for (int l = 0; l < s; ++l)
    p.chunk[l] = int(t.safe_k[l]) / p.tile_k * p.tile_k;
  p.tile_m = p.tile_n = 128;
  if (!plan_blocks(d, c.workspace_limit, &p))
    return native(RejectReason::Workspace);
  // A failure here would contradict L3 => L4; refuse rather than assume.
  return plan_certify(p, d, c, st) ? p
                                   : native(RejectReason::ContractNotProvable);
}
// Reasons that need no search. None = go on.
RejectReason early(const ProblemStats &st, const DeviceCaps &caps) {
  if (!arch_supported(caps))
    return RejectReason::UnsupportedArch;
  return st.a.nonfinite || st.b.nonfinite ? RejectReason::NonFinite
                                          : RejectReason::None;
}

// One field list for both directions of the encoding.
template <class P, class F> void fields(P &p, F &&f) {
  f(p.scheme), f(p.arch), f(p.basis_s), f(p.tile_m), f(p.tile_n), f(p.tile_k);
  f(p.stages), f(p.modulus_group), f(p.qa), f(p.qb), f(p.sum_length);
  for (auto &c : p.chunk)
    f(c);
  f(p.variant), f(p.block_m), f(p.block_n), f(p.block_k), f(p.strassen);
  f(p.outliers), f(p.windows), f(p.prepared), f(p.workspace_bytes), f(p.fallback_reason), f(p.pairwise), f(p.repaired), f(p.scaled_k);
}
constexpr uint32_t kMagic = 0x504d5352; // "RSMP"
constexpr size_t kPlanBytes =
    2 * 4 + (10 + basis::kMaxModuli + 7) * 4 + 7 * 8;
void put(uint8_t *&o, uint64_t v, size_t n) {
  for (size_t i = 0; i < n; ++i)
    *o++ = uint8_t(v >> (8 * i));
}
uint64_t get(const uint8_t *&in, size_t n) {
  uint64_t v = 0;
  for (size_t i = 0; i < n; ++i)
    v |= uint64_t(*in++) << (8 * i);
  return v;
}
} // namespace

bool arch_supported(const DeviceCaps &c) { return c.sm_major * 10 + c.sm_minor == kArch; }

int64_t outlier_copies(const ProblemDesc &d, int outliers) {
  int64_t a = 0, b = 0;
  if (!outliers)
    return 0;
  if ((d.trans_a && !blas::mul_nonneg(d.m, d.k, &a)) ||
      (!d.trans_b && !blas::mul_nonneg(d.n, d.k, &b)) || a > INT64_MAX / 16 ||
      b > INT64_MAX / 16)
    return -1; // rejected by gemm_layout
  return a + b;
}

bool plan_layout(const KernelPlan &p, const ProblemDesc &d, blas::GemmLayout *out) {
  return (p.strassen | 1) == 1 &&
         blas::gemm_layout({d.m, d.n, d.k, p.basis_s, p.block_m, p.block_n, p.block_k,
                            p.variant == 0, p.strassen != 0, p.prepared,
                            outlier_copies(d, p.outliers), p.strassen ? p.modulus_group : 0},
                           out);
}

bool plan_blocks(const ProblemDesc &d, uint64_t limit, KernelPlan *p, int64_t panel_k) {
  constexpr int64_t kTile = 128;
  auto fits = [&](int64_t bm, int64_t bn, int64_t bk) {
    p->block_m = bm, p->block_n = bn, p->block_k = bk;
    blas::GemmLayout w;
    if (!plan_layout(*p, d, &w) || (limit && uint64_t(w.bytes) > limit))
      return false;
    p->workspace_bytes = uint64_t(w.bytes);
    return true;
  };
  auto half = [](int64_t x) { return (x / 2 + kTile - 1) / kTile * kTile; };
  // Halve the longer side, so A and B planes shrink together and the number of
  // repeated encodings stays small.
  auto shrink = [&](int64_t &bm, int64_t &bn) {
    int64_t &side = bn >= bm ? bn : bm;
    if (side <= kTile)
      return false;
    side = half(side);
    return true;
  };
  if (panel_k <= 0) {
    // In units of the residues of C: 5.25 at once, 3.6 in two groups, 2.75 in three; 3 without
    // Strassen (s = 16; groups of unequal size need a little more).
    for (int parts = 1; p->strassen && parts <= 3; ++parts) {
      p->modulus_group = (p->basis_s + parts - 1) / parts;
      if (fits(d.m, d.n, d.k))
        return true;
    }
    p->strassen = 0, p->modulus_group = p->basis_s;
    if (fits(d.m, d.n, d.k))
      return true;
    if (p->prepared)
      return fits(d.m, d.n, d.k);
    int64_t bm = d.m, bn = d.n;
    do
      if (fits(bm, bn, d.k))
        return true;
    while (shrink(bm, bn));
  }
  p->strassen = 0, p->modulus_group = p->basis_s;
  if (p->variant || p->prepared)
    return false;
  int64_t bm = d.m, bn = d.n;
  if (panel_k <= 0) { // C in one piece, so every operand is encoded once
    for (int64_t bk = d.k; bk > kTile;)
      if (fits(bm, bn, bk = half(bk)))
        return true;
    return false;
  }
  do
    if (fits(bm, bn, std::min(panel_k, d.k)))
      return true;
  while (shrink(bm, bn));
  return false;
}

int plan_select(const ProblemDesc &d, const Contract &c, const ProblemStats &st,
                const DeviceCaps &caps, KernelPlan *out) {
  if (!out || !valid(d, c))
    return 1;
  if (RejectReason why = early(st, caps); why != RejectReason::None) {
    *out = native(why);
    return 0;
  }
  for (int s = kMinS; s <= basis::kMaxModuli; ++s)
    if (provable(s, d, c, st)) {
      *out = build(s, budget(*find_basis(s), d.k, st), 0, d, c, st);
      return 0;
    }
  *out = native(RejectReason::PBasisExhausted);
  return 0;
}

bool plan_gaussian(const ProblemDesc &d, const Contract &c, const ProblemStats &st,
                   GaussianPlan *out) {
  if (!out || !valid(d, c) || st.split.outliers)
    return false;
  for (int s = 2; s <= basis::kMaxGaussian; ++s) {
    const basis::Table &t = *basis::kGaussianTables[s - 2];
    const BitBudget q = budget(t, d.k, st);
    if (!q.ok || !contract_holds(c, st, d.k, q.qa, q.qb))
      continue;
    *out = {s, q.qa, q.qb, {}};
    for (int l = 0; l < s; ++l)
      out->chunk[l] = int(t.safe_k[l]) / 64 * 64;
    return true;
  }
  return false;
}

int repair_budgets(const ProblemDesc &d, const ProblemStats &st,
                   RepairBudget (&out)[kMaxBudgets]) {
  int count = 0;
  for (int s = kMinS; s <= basis::kMaxModuli; ++s) {
    const basis::Table *t = find_basis(s);
    const BitBudget q = t ? budget(*t, d.k, st) : BitBudget{};
    if (q.ok && (!st.split.outliers || split_fits(st.split, d.k, q.qa, q.qb)))
      out[count++] = {s, q.qa, q.qb};
  }
  return count;
}

int plan_select_repaired(const ProblemDesc &d, const Contract &c, const ProblemStats &st,
                         const DeviceCaps &caps, const RepairBudget *budgets, int count,
                         const uint64_t *failing, KernelPlan *out) {
  if (!out || !budgets || !failing || count < 0 || !valid(d, c) ||
      c.accuracy != Accuracy::NativeCompat)
    return 1;
  if (RejectReason why = early(st, caps); why != RejectReason::None) {
    *out = native(why);
    return 0;
  }
  int best = -1;
  double least = 0;
  for (int i = 0; i < count; ++i) {
    if (failing[i] > uint64_t(repair_limit(d.m, d.n)))
      continue;
    const double cost = double(budgets[i].s) * double(d.m) * double(d.n) + 10400. * double(failing[i]);
    if (best < 0 || cost < least)
      best = i, least = cost;
  }
  *out = best < 0 ? native(RejectReason::PBasisExhausted)
                  : build(budgets[best].s, {budgets[best].qa, budgets[best].qb, true}, 0, d, c, st,
                          int64_t(failing[best]));
  return 0;
}

int plan_select_prepared(const ProblemDesc &d, const Contract &c, const ProblemStats &st,
                         const DeviceCaps &caps, const PreparedBits &have,
                         KernelPlan *out) {
  if (!out || !valid(d, c) || (!have.q_a && !have.q_b) || have.q_a < 0 || have.q_b < 0)
    return 1;
  if (RejectReason why = early(st, caps); why != RejectReason::None) {
    *out = native(why);
    return 0;
  }
  const int top = std::min(have.q_a ? have.s_a : basis::kMaxModuli,
                           have.q_b ? have.s_b : basis::kMaxModuli);
  // The moduli of a basis are the first ones of every larger basis, so the
  // leading planes of an operand can be used on their own.
  for (int s = kMinS; s <= top; ++s) {
    const basis::Table &t = *find_basis(s);
    const BitBudget all = budget(t, d.k, st);
    const int total = all.qa + all.qb;
    const BitBudget q{have.q_a ? have.q_a : std::min(total - have.q_b, 127),
                      have.q_b ? have.q_b : std::min(total - have.q_a, 127), true};
    // The bits may be split unevenly: L for this split.
    if (all.ok && q.qa > 0 && q.qb > 0 && q.qa + q.qb <= total &&
        longest_sum(t, q.qa + q.qb, d.k) >= sum_length(st, d.k, q.qa, q.qb) &&
        contract_holds(c, st, d.k, q.qa, q.qb)) {
      *out = build(s, q, (have.q_a != 0) | (have.q_b != 0) << 1, d, c, st);
      return 0;
    }
  }
  *out = native(RejectReason::PBasisExhausted);
  return 0;
}

bool product_stats_useful(const ProblemDesc &d, const Contract &c,
                          const ProblemStats &st, const KernelPlan &p) {
  if (c.accuracy != Accuracy::NativeCompat || st.product.windows ||
      (p.scheme == Scheme::Native &&
       p.fallback_reason != RejectReason::PBasisExhausted))
    return false;
  for (int s = kMinS; s <= basis::kMaxModuli; ++s) {
    BitBudget q = budget(*find_basis(s), d.k, st);
    if (q.ok && (q.qa >= 53 || q.qa >= st.a.need_bits) &&
        (q.qb >= 53 || q.qb >= st.b.need_bits))
      return p.scheme == Scheme::Native || p.basis_s > s + 1;
  }
  return false; // K alone exhausts every basis
}

int PlanCache::select(const ProblemDesc &d, const Contract &c,
                      const ProblemStats &st, const DeviceCaps &caps,
                      KernelPlan *out) {
  if (!out || !valid(d, c))
    return 1;
  if (RejectReason why = early(st, caps); why != RejectReason::None) {
    *out = native(why);
    return 0;
  }
  auto bin = [](int64_t x) { return int(std::bit_width(uint64_t(x))); };
  // Column-major binary64 is the only layout / dtype so far.
  Key key{int(st.product.windows), st.split.outliers, kArch, int(kPlanVersion) | c.moduli << 8, d.trans_a,
          d.trans_b,    bin(d.m),          bin(d.n),
          bin(d.k),     st.a.need_bits,    st.b.need_bits,
          int(c.accuracy), std::bit_cast<uint64_t>(c.atol),
          std::bit_cast<uint64_t>(c.rtol), c.workspace_limit};
  auto it = s_.find(key);
  if (it != s_.end() && provable(it->second, d, c, st) &&
      !provable(it->second - 1, d, c, st)) {
    ++hits;
    *out = build(it->second, budget(*find_basis(it->second), d.k, st), 0, d, c, st);
    return 0;
  }
  ++misses;
  int rc = plan_select(d, c, st, caps, out);
  if (!rc && out->scheme == Scheme::ModularCRT)
    s_[key] = out->basis_s;
  return rc;
}

size_t plan_serialize(const KernelPlan &p, void *buf, size_t cap) {
  if (!buf || cap < kPlanBytes)
    return kPlanBytes;
  auto *o = static_cast<uint8_t *>(buf);
  put(o, kMagic, 4);
  put(o, kPlanVersion, 4);
  fields(p, [&](const auto &v) { put(o, uint64_t(v), sizeof(v)); });
  return kPlanBytes;
}
int plan_deserialize(const void *buf, size_t len, KernelPlan *out) {
  if (!buf || !out || len < 8)
    return 1;
  auto *in = static_cast<const uint8_t *>(buf);
  if (get(in, 4) != kMagic)
    return 1;
  if (get(in, 4) != kPlanVersion)
    return 2;
  if (len < kPlanBytes)
    return 1;
  KernelPlan p{};
  fields(p, [&](auto &v) {
    v = static_cast<std::remove_reference_t<decltype(v)>>(get(in, sizeof(v)));
  });
  *out = p;
  return 0;
}
} // namespace residuum::dispatch
