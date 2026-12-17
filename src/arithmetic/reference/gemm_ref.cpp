#include "gemm_ref.h"
#include "arithmetic/crt/crt_e.h"
#include "arithmetic/quantize/quantize.h"
#include "arithmetic/rns/residue.h"
#include <algorithm>
#include <bit>
#include <cstdlib>
namespace residuum::arith {
namespace {
using i64 = int64_t;
bool quantize(const double *data, i64 ld, i64 count, i64 k, bool rows, int q,
              std::vector<Integer<4>> &x, std::vector<int> &scales,
              std::vector<bool> &exact, Integer<4> &peak) {
  x.resize(count * k);
  for (i64 i = 0; i < count; ++i) {
    auto bits = [&](i64 h) {
      return std::bit_cast<uint64_t>(data[rows ? i + h * ld : h + i * ld]);
    };
    VecStats s{};
    for (i64 h = 0; h < k; ++h) {
      auto b = bits(h);
      if (classify(b) >= FpClass::Inf)
        return false;
      stats_accumulate(s, b);
    }
    bool lossless;
    int a = scale_exponent(s, q, &lossless);
    scales.push_back(a);
    exact.push_back(lossless);
    for (i64 h = 0; h < k; ++h) {
      auto &z = x[rows ? i + h * count : h + i * k];
      z.neg = quantize_one(bits(h), a, z.limb, 4);
      if (compare(z.limb, peak.limb, 4) > 0)
        peak = z;
    }
  }
  return true;
}
void encode(const basis::Table &t, const std::vector<Integer<4>> &x,
            std::vector<int8_t> &r) {
  r.reserve(x.size() * t.s);
  for (int l = 0; l < t.s; ++l)
    for (auto &z : x)
      r.push_back(residue_centered(z.limb, 4, z.neg, t.moduli[l]));
}
bool valid(i64 rows, i64 cols, i64 ld) {
  return rows > 0 && cols > 0 && ld >= rows &&
         ld <= INT64_MAX / cols / sizeof(double);
}
} // namespace
RefStatus gemm_with_budget(BitBudget q, const basis::Table &t, i64 m, i64 n,
                           i64 k, const double *A, i64 lda, const double *B,
                           i64 ldb, uint64_t *C, i64 ldc, RefDebug *dbg) {
  if (!q.ok || q.qa < 1 || q.qa > 127 || q.qb < 1 || q.qb > 127 || !A || !B ||
      !C || !valid(m, k, lda) || !valid(k, n, ldb) || !valid(m, n, ldc) ||
      std::max({m * k, k * n, m * n}) > INT64_MAX / (4 * t.s))
    return RefStatus::PlanRejected;
  RefDebug d;
  Integer<4> u, v;
  if (!quantize(A, lda, m, k, true, q.qa, d.X, d.a, d.exact_a, u) ||
      !quantize(B, ldb, n, k, false, q.qb, d.Y, d.b, d.exact_b, v))
    return RefStatus::NonFinite;
  d.certificate = certify(t, k, u.limb, v.limb, 4, 32);
  if (!d.certificate.unique_crt)
    return RefStatus::PlanRejected;
  encode(t, d.X, d.xr);
  encode(t, d.Y, d.yr);
  d.residues.resize(m * n * t.s);
  d.Z.resize(m * n);
  for (i64 j = 0; j < n; ++j)
    for (i64 i = 0; i < m; ++i) {
      uint32_t r[basis::kMaxModuli]{};
      for (int l = 0; l < t.s; ++l) {
        auto p = t.moduli[l];
        for (i64 start = 0; start < k; start += d.certificate.chunk[l]) {
          int32_t acc = 0;
          auto end = std::min(k, start + d.certificate.chunk[l]);
          for (i64 h = start; h < end; ++h) {
            i64 next = i64(acc) +
                       d.xr[(l * k + h) * m + i] * d.yr[(l * n + j) * k + h];
            if (next < INT32_MIN || next > INT32_MAX)
              std::abort();
            acc = int32_t(next);
          }
          r[l] = addmod(r[l], reduce_acc(acc, p), p);
        }
        d.residues[(l * n + j) * m + i] = r[l];
      }
      auto &z = d.Z[j * m + i];
      z.neg = crt_e(t, r, z.limb);
      C[j * ldc + i] = pack_rne(z.limb, t.crt_e_limbs, z.neg, d.a[i] + d.b[j]);
    }
  if (dbg)
    *dbg = std::move(d);
  return RefStatus::Ok;
}
RefStatus gemm_ref(const basis::Table &t, i64 m, i64 n, i64 k, const double *A,
                   i64 lda, const double *B, i64 ldb, uint64_t *C, i64 ldc,
                   RefDebug *dbg) {
  return gemm_with_budget(plan_bits(t, k), t, m, n, k, A, lda, B, ldb, C, ldc,
                          dbg);
}
} // namespace residuum::arith
