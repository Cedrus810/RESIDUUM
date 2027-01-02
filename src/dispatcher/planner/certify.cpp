#include "arithmetic/bounds/certify.h"
#include "blas/gemm/layout.h"
#include "dispatcher/planner/contract_check.h"
#include "dispatcher/planner/planner.h"
#include <algorithm>
#include <bit>
namespace residuum::dispatch {
using namespace residuum::arith;

bool contract_holds(const Contract &c, const ProblemStats &st, int64_t k,
                    int qa, int qb) {
  return contract_check(c, st, k, qa, qb);
}

// Everything that does not depend on the data, for |X| <= 2^ub, |Y| <= 2^vb.
static bool plan_sound(const KernelPlan &p, const ProblemDesc &d, const Contract &c,
                       int ub, int vb) {
  if (p.scheme != Scheme::ModularCRT || p.scaled_k || d.m < 1 || d.n < 1 || d.k < 1 ||
      p.qa < 1 || p.qa > 127 || p.qb < 1 || p.qb > 127 ||
      (p.variant != 0 && p.variant != 1) || (p.outliers && p.outliers != kOutliers) ||
      p.windows > kAllWindows || (p.outliers && p.prepared) ||
      (p.variant == 1 && (p.outliers || p.prepared)) || p.repaired < 0 ||
      (p.repaired && !p.pairwise) || (p.pairwise && p.prepared))
    return false;
  const basis::Table *t = find_basis(p.basis_s);
  if (!t)
    return false;
  if (p.cs_scaling) {
    if (c.accuracy != Accuracy::NativeLevel || p.outliers || p.prepared || p.pairwise ||
        p.variant != 0 || !(cs_radius(p.basis_s, d.k) > 1.0))
      return false;
    for (int l = 0; l < t->s; ++l) {
      const int safe = int(t->safe_k[l]) / p.tile_k * p.tile_k;
      if (p.chunk[l] < 1 || p.chunk[l] > safe || p.chunk[l] % p.tile_k)
        return false;
    }
    blas::GemmLayout w;
    return plan_layout(p, d, &w) && p.workspace_bytes >= uint64_t(w.bytes) &&
           (!c.workspace_limit || p.workspace_bytes <= c.workspace_limit);
  }
  uint32_t u[4]{}, v[4]{};
  u[ub / 32] = 1u << (ub % 32);
  v[vb / 32] = 1u << (vb % 32);
  if (p.sum_length < 1 || p.sum_length > d.k)
    return false;
  Certificate cert = certify(*t, p.sum_length, u, v, 4, p.tile_k);
  if (!cert.unique_crt)
    return false;
  for (int l = 0; l < t->s; ++l)
    if (p.chunk[l] < 1 || p.chunk[l] > cert.chunk[l] || p.chunk[l] % p.tile_k)
      return false;
  blas::GemmLayout w;
  return plan_layout(p, d, &w) && p.workspace_bytes >= uint64_t(w.bytes) &&
         (!c.workspace_limit || p.workspace_bytes <= c.workspace_limit);
}

bool plan_certify_static(const KernelPlan &p, const ProblemDesc &d, const Contract &c) {
  return !p.pairwise && plan_sound(p, d, c, p.qa, p.qb);
}

bool plan_certify(const KernelPlan &p, const ProblemDesc &d, const Contract &c,
                  const ProblemStats &st) {
  if (st.a.nonfinite || st.b.nonfinite || p.outliers != st.split.outliers ||
      p.windows != st.product.windows)
    return false;
  if (p.cs_scaling) {
    if (!plan_sound(p, d, c, p.qa, p.qb))
      return false;
    if (!st.a.nonzero || !st.b.nonzero)
      return true;
    const ErrorSample &e = st.sample;
    return e.cs_valid && e.pairs && !e.unresolved &&
           double(e.cs_a[p.basis_s]) + double(e.cs_b[p.basis_s]) <= 1.0;
  }
  if (sum_length(st, d.k, p.qa, p.qb) > p.sum_length)
    return false;
  // |X| <= 2^min(q, need_bits): 2^q by L2, and an exact vector is
  // |x| / 2^lsb < 2^need_bits. With a split the scale is not raised to the lowest
  // set bit: 2^q only.
  const int ub = p.outliers ? p.qa : std::min(p.qa, std::max(st.a.need_bits, 0));
  const int vb = p.outliers ? p.qb : std::min(p.qb, std::max(st.b.need_bits, 0));
  return ub >= 0 && vb >= 0 && ub <= 127 && vb <= 127 && plan_sound(p, d, c, ub, vb) &&
         (p.pairwise   ? c.accuracy == Accuracy::NativeCompat &&
                               (!p.outliers || split_fits(st.split, d.k, p.qa, p.qb))
                         : contract_holds(c, st, d.k, p.qa, p.qb));
}
} // namespace residuum::dispatch
