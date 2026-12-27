// B-book Task 18: planner, certificates, serialization, cache. CPU only.
// Certified plans are executed with the CPU reference and checked with GMP
// rationals; every inequality uses the true norms, not the planner's bounds.
#include "dispatcher/planner/tuning.h"
#include <cstdio>
#include <fstream>
#include "arithmetic/reference/gemm_ref.h"
#include "blas/gemm/layout.h"
#include "common/check.h"
#include "common/generators.h"
#include "common/split_reference.h"
#include "dispatcher/planner/contract_check.h"
#include "dispatcher/planner/planner.h"
#include "arithmetic/bounds/plan_bits.h"
#include "dispatcher/planner/contract_check.h"
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
using namespace residuum;
using namespace residuum::arith;
using namespace residuum::dispatch;
using namespace residuum::test;
using std::vector;

static const DeviceCaps kSm120{12, 0};
static const uint64_t *bits(const vector<double> &x) {
  return reinterpret_cast<const uint64_t *>(x.data());
}
static ProblemStats stats_of(const Pair &p, int m, int n, int k) {
  return {side_stats_host(0, m, k, bits(p.a), m),
          side_stats_host(1, k, n, bits(p.b), k)};
}
static mpq_class exact(Up u) { return scaled(mpq_class(mpz_class(u.m)), u.e); }
static mpq_class pow2(int e) { return scaled(1, e); }
static bool same(const KernelPlan &x, const KernelPlan &y) {
  // Field-wise through the encoding, padding excluded.
  uint8_t a[256], b[256];
  size_t n = plan_serialize(x, a, sizeof a);
  CHECK(n <= sizeof a && plan_serialize(y, b, sizeof b) == n);
  return !std::memcmp(a, b, n);
}

static void directed_rounding() {
  std::mt19937_64 rng(18);
  auto draw = [&] {
    uint64_t m = rng() >> (rng() % 64);
    if (rng() % 8 == 0)
      m = ~0ull - rng() % 3;
    if (rng() % 8 == 0)
      m = 1ull << (rng() % 64);
    return up_make(m, int(rng() % 200) - 100);
  };
  const mpq_class ulp = 1 + pow2(-62);
  for (int i = 0; i < 200000; ++i) {
    Up a = draw(), b = draw();
    mpq_class x = exact(a), y = exact(b), s = exact(up_add(a, b)),
              p = exact(up_mul(a, b));
    CHECK(s >= x + y && s <= (x + y) * ulp);
    CHECK(p >= x * y && p <= x * y * ulp);
    CHECK(up_less(a, b) == (x < y));
    uint64_t v = rng() >> (rng() % 64);
    v += !v;
    if (i < 64)
      v = 1ull << i;
    mpq_class r = exact(up_recip(v)), t = mpq_class(1) / mpq_class(mpz_class(v));
    CHECK(r >= t && r <= t * ulp);
  }
  std::cout << "PASS directed rounding: 200000 cases vs GMP\n";
}

// Every ProblemStats field bounds the true quantity from the right side.
static void check_stats(const Pair &p, int m, int n, int k,
                        const ProblemStats &st, const vector<mpq_class> &l1a,
                        const vector<mpq_class> &l1b,
                        const vector<mpq_class> &ia,
                        const vector<mpq_class> &ib) {
  auto side = [&](const SideStats &s, const vector<mpq_class> &l1,
                  const vector<mpq_class> &inf) {
    for (size_t i = 0; i < l1.size(); ++i) {
      if (l1[i] == 0)
        continue;
      CHECK(s.nonzero);
      CHECK(l1[i] <= exact(s.l1_max));
      CHECK(l1[i] / inf[i] <= mpq_class(mpz_class(s.ratio)) * pow2(-32));
      int e = 0;
      std::frexp(inf[i].get_d(), &e);
      mpq_class unit = pow2(e - 1 - kNormBits);
      CHECK(mpq_class(mpz_class(s.inf_min)) * unit <= inf[i]);
      CHECK(mpq_class(mpz_class(s.l1_min)) * unit <= l1[i]);
      CHECK(e - 1 <= s.emax);
    }
  };
  side(st.a, l1a, ia);
  side(st.b, l1b, ib);
  (void)p, (void)m, (void)n, (void)k;
}

static void soundness() {
  const Family families[] = {
      Family::Uniform, Family::Hpl,       Family::Phi,    Family::Phi,
      Family::Phi,     Family::Scaled,    Family::Cancel, Family::Sparse,
      Family::Normal,  Family::RankDef,   Family::Tie,    Family::Zero,
      Family::MinNormal, Family::Subnormal, Family::NearOverflow};
  const int shapes[][3] = {{1, 2, 1}, {7, 12, 5}, {33, 64, 17}, {64, 64, 64}};
  vector<Contract> contracts{{Accuracy::NativeCompat}, {Accuracy::FastFp64}};
  for (double r : {0.0, 1e-18, 1e-15, 1e-12, 1e-6})
    contracts.push_back({Accuracy::Bounded, 0, r});
  for (double t : {1e-300, 1e-20, 1e-10, 1e3})
    contracts.push_back({Accuracy::Bounded, t, 0});
  contracts.push_back({Accuracy::Bounded, 1e-12, 1e-14});
  long relaxed = 0, plans = 0, natives = 0, elements = 0, infinite = 0;
  int fi = 0;
  for (Family f : families) {
    double phi = fi == 3 ? 2 : fi == 4 ? 4 : 1;
    ++fi;
    for (auto &sh : shapes) {
      int m = sh[0], k = sh[1], n = sh[2];
      Pair p = generate(f, m, k, n, 1800 + fi * 11 + m, phi);
      const ProblemStats st = stats_of(p, m, n, k),
                         full = problem_stats_host(m, n, k, bits(p.a), bits(p.b)),
                         fine = problem_stats_host(m, n, k, bits(p.a), bits(p.b), 2),
                         wide = problem_stats_host(m, n, k, bits(p.a), bits(p.b),
                                                   kAllWindows);
      vector<mpq_class> l1a(m), l1b(n), ia(m), ib(n), truth(size_t(m) * n),
          sum(size_t(m) * n); // sum = |A||B|
      for (int h = 0; h < k; ++h)
        for (int i = 0; i < m; ++i) {
          mpq_class x = abs(mpq_class(p.a[size_t(h) * m + i]));
          l1a[i] += x;
          ia[i] = std::max(ia[i], x);
        }
      for (int j = 0; j < n; ++j)
        for (int h = 0; h < k; ++h) {
          mpq_class x = abs(mpq_class(p.b[size_t(j) * k + h]));
          l1b[j] += x;
          ib[j] = std::max(ib[j], x);
        }
      for (int j = 0; j < n; ++j)
        for (int i = 0; i < m; ++i)
          for (int h = 0; h < k; ++h) {
            mpq_class x = mpq_class(p.a[size_t(h) * m + i]) *
                          mpq_class(p.b[size_t(j) * k + h]);
            truth[size_t(j) * m + i] += x;
            sum[size_t(j) * m + i] += abs(x);
          }
      check_stats(p, m, n, k, st, l1a, l1b, ia, ib);
      int last_s = -1;
      vector<uint64_t> C(size_t(m) * n);
      RefDebug d;
      int cheap_s = 0;
      for (size_t ci = 0; ci <= contracts.size() + 2; ++ci) {
        // Entry 0 without, the last three with window 0, window 1 and all
        // windows of |A||B|.
        const bool with_product = ci >= contracts.size();
        const Contract &c = contracts[with_product ? 0 : ci];
        const ProblemStats &use = !with_product                 ? st
                                  : ci == contracts.size()     ? full
                                  : ci == contracts.size() + 1 ? fine
                                                               : wide;
        KernelPlan plan;
        ProblemDesc desc{m, n, k, 0, 0};
        CHECK(plan_select(desc, c, use, kSm120, &plan) == 0);
        const int chosen_s = plan.scheme == Scheme::Native ? 99 : plan.basis_s;
        if (ci == 0)
          cheap_s = chosen_s;
        if (with_product) {
          CHECK(chosen_s <= cheap_s); // more evidence never costs moduli
          // The gate never skips a gain of two or more moduli.
          KernelPlan first;
          CHECK(plan_select(desc, c, st, kSm120, &first) == 0);
          if (chosen_s + 1 < cheap_s)
            CHECK(product_stats_useful(desc, c, st, first));
          relaxed += chosen_s < cheap_s;
        }
        if (plan.scheme == Scheme::Native) {
          CHECK(plan.fallback_reason == RejectReason::PBasisExhausted);
          ++natives;
          continue;
        }
        CHECK(plan_certify(plan, desc, c, use));
        ++plans;
        if (plan.basis_s != last_s) {
          CHECK(gemm_with_budget({plan.qa, plan.qb, true},
                                 *find_basis(plan.basis_s), m, n, k, p.a.data(),
                                 m, p.b.data(), k, C.data(), m,
                                 &d) == RefStatus::Ok);
          last_s = plan.basis_s;
        }
        for (int j = 0; j < n; ++j)
          for (int i = 0; i < m; ++i) {
            size_t x = size_t(j) * m + i;
            mpq_class ea = scaled(!d.exact_a[i], d.a[i] - 1),
                      eb = scaled(!d.exact_b[j], d.b[j] - 1);
            mpq_class bound = ea * l1b[j] + eb * l1a[i] + k * ea * eb, tol = 0;
            if (c.accuracy == Accuracy::FastFp64)
              tol = mpq_class("1/100000000000000") * ia[i] * ib[j];
            if (c.accuracy == Accuracy::NativeCompat)
              tol = pow2(-53) * sum[x];
            if (c.accuracy == Accuracy::Bounded)
              tol = mpq_class(c.atol) + mpq_class(c.rtol) * l1a[i] * ib[j];
            CHECK(bound <= tol);
            double out = std::bit_cast<double>(C[x]);
            if (!std::isfinite(out)) {
              ++infinite;
              continue;
            }
            int e = int((C[x] >> 52) & 2047);
            CHECK(abs(mpq_class(out) - truth[x]) <=
                  tol + pow2(std::max(e, 1) - 1076));
            ++elements;
          }
      }
    }
  }
  CHECK(relaxed > 0);
  std::cout << "PASS certify soundness: " << plans << " certified plans, "
            << relaxed << " with fewer moduli thanks to |A||B|, "
            << natives << " native, " << elements
            << " elements vs GMP, 0 counterexamples, " << infinite
            << " infinite outputs skipped\n";
}

static int chosen(const ProblemDesc &d, const Contract &c,
                  const ProblemStats &st) {
  KernelPlan p;
  CHECK(plan_select(d, c, st, kSm120, &p) == 0);
  return p.scheme == Scheme::ModularCRT ? p.basis_s : basis::kMaxModuli + 1;
}
static void monotone() {
  long cases = 0;
  for (Family f : {Family::Uniform, Family::Normal, Family::Phi, Family::Scaled})
    for (double phi : {1.0, 2.0, 4.0}) {
      Pair p = generate(f, 16, 64, 16, 99, phi);
      ProblemStats st = stats_of(p, 16, 16, 64);
      auto s_of = [&](int64_t k, Contract c) {
        ++cases;
        return chosen({16, 16, k, 0, 0}, c, st);
      };
      for (Contract c : {Contract{Accuracy::NativeCompat},
                         Contract{Accuracy::FastFp64},
                         Contract{Accuracy::Bounded, 0, 1e-13},
                         Contract{Accuracy::Bounded, 1e-9, 0}}) {
        int last = 0;
        for (int64_t k = 1; k < int64_t(1) << 31; k = k * 3 / 2 + 1) {
          int s = s_of(k, c);
          CHECK(s >= last);
          last = s;
        }
      }
      for (int64_t k : {64, 8192}) {
        int last_r = 99, last_t = 99;
        for (int e = -80; e <= 0; ++e) {
          int r = s_of(k, {Accuracy::Bounded, 0, std::ldexp(1, e)});
          int t = s_of(k, {Accuracy::Bounded, std::ldexp(1, e), 0});
          CHECK(r <= last_r && t <= last_t);
          CHECK(s_of(k, {Accuracy::Bounded, 0, 0}) >= r);
          last_r = r;
          last_t = t;
        }
      }
    }
  std::cout << "PASS basis choice monotone in K and tolerance: " << cases
            << " selections\n";
}

static void directed_cases() {
  const Contract compat{Accuracy::NativeCompat};
  KernelPlan p;
  // Small integers: all exact, few moduli.
  Pair ints{vector<double>(64 * 64), vector<double>(64 * 64)};
  std::mt19937_64 rng(5);
  for (auto *v : {&ints.a, &ints.b})
    for (double &x : *v)
      x = double(int(rng() % 2001) - 1000);
  ProblemDesc d{64, 64, 64, 0, 0};
  CHECK(plan_select(d, compat, stats_of(ints, 64, 64, 64), kSm120, &p) == 0);
  CHECK(p.scheme == Scheme::ModularCRT && p.variant == 0 &&
        p.fallback_reason == RejectReason::None && p.basis_s < 16);
  std::cout << "  integers |x| <= 1000, K=64: s = " << p.basis_s << '\n';
  // Wide dynamic range, large K.
  Pair wide = generate(Family::Phi, 4, 8192, 4, 7, 4);
  ProblemStats ws = stats_of(wide, 4, 4, 8192);
  ProblemDesc wd{4, 4, 8192, 0, 0};
  CHECK(plan_select(wd, compat, ws, kSm120, &p) == 0);
  CHECK(p.scheme == Scheme::Native &&
        p.fallback_reason == RejectReason::PBasisExhausted);
  CHECK(!plan_certify(p, wd, compat, ws));
  // Non-finite input, wrong architecture.
  Pair bad = ints;
  bad.a[77] = std::numeric_limits<double>::quiet_NaN();
  CHECK(plan_select(d, compat, stats_of(bad, 64, 64, 64), kSm120, &p) == 0);
  CHECK(p.scheme == Scheme::Native &&
        p.fallback_reason == RejectReason::NonFinite);
  ProblemStats is = stats_of(ints, 64, 64, 64);
  CHECK(plan_select(d, compat, is, DeviceCaps{8, 9}, &p) == 0);
  CHECK(p.fallback_reason == RejectReason::UnsupportedArch);
  // Workspace limits: one block -> M/N blocks -> native.
  ProblemDesc big{4096, 4096, 4096, 0, 0};
  Contract lim = compat;
  CHECK(plan_select(big, lim, is, kSm120, &p) == 0 && p.variant == 0);
  uint64_t v0 = p.workspace_bytes;
  CHECK(p.block_m == 4096 && p.block_n == 4096);
  for (uint64_t limit = v0 - 1; limit > 8 << 20; limit = limit * 3 / 4) {
    lim.workspace_limit = limit;
    CHECK(plan_select(big, lim, is, kSm120, &p) == 0 && p.variant == 0 &&
          p.workspace_bytes <= limit && p.block_m * p.block_n < 4096 * 4096 &&
          plan_certify(p, big, lim, is));
  }
  lim.workspace_limit = 1 << 20;
  CHECK(!plan_certify(p, big, lim, is));
  CHECK(plan_select(big, lim, is, kSm120, &p) == 0);
  CHECK(p.scheme == Scheme::Native &&
        p.fallback_reason == RejectReason::Workspace);
  // Strassen: only when every side is long enough; with less memory the moduli in two and in
  // three groups, then dropped, before C is split.
  const int64_t L = kStrassenMin;
  Contract room = compat;
  for (ProblemDesc x : {ProblemDesc{L - 1, L, L, 0, 0}, ProblemDesc{L, L - 1, L, 0, 0},
                        ProblemDesc{L, L, L - 1, 0, 0}})
    CHECK(plan_select(x, room, is, kSm120, &p) == 0 && !p.strassen);
  const ProblemDesc huge{L + 1, L, L + 3, 0, 1};
  CHECK(plan_select(huge, room, is, kSm120, &p) == 0 && p.strassen == 1 &&
        plan_certify(p, huge, room, is));
  room.workspace_limit = p.workspace_bytes - 1;
  CHECK(!plan_certify(p, huge, room, is));
  {
    KernelPlan q = p;
    q.strassen = 2;
    CHECK(!plan_certify(q, huge, compat, is));
    q = p;
    q.block_n = L / 2;
    CHECK(!plan_certify(q, huge, compat, is));
    q = p;
    q.variant = 1;
    CHECK(!plan_certify(q, huge, compat, is));
  }
  const ProblemStats us = stats_of(generate(Family::Uniform, 64, 64, 64, 3, 1), 64, 64, 64);
  room.workspace_limit = 0;
  for (int parts = 1; parts <= 3; ++parts) {
    CHECK(plan_select(huge, room, us, kSm120, &p) == 0 && p.strassen == 1 && p.basis_s > 9 &&
          p.modulus_group == (p.basis_s + parts - 1) / parts && p.block_m == huge.m &&
          p.block_n == huge.n && plan_certify(p, huge, room, us));
    CHECK(!room.workspace_limit || p.workspace_bytes <= room.workspace_limit);
    room.workspace_limit = p.workspace_bytes - 1;
  }
  CHECK(plan_select(huge, room, us, kSm120, &p) == 0 && !p.strassen &&
        p.modulus_group == p.basis_s && p.workspace_bytes <= room.workspace_limit &&
        plan_certify(p, huge, room, us));
  // A long K: one tile of C with the whole K does not fit, K panels do.
  const ProblemDesc deep{200, 300, 1 << 22, 0, 1};
  Contract tight = compat;
  CHECK(plan_select(deep, tight, is, kSm120, &p) == 0 && p.block_k == deep.k);
  tight.workspace_limit = 64 << 20;
  CHECK(plan_select(deep, tight, is, kSm120, &p) == 0 &&
        p.scheme == Scheme::ModularCRT && p.block_m == 200 && p.block_n == 300 &&
        p.block_k < deep.k && p.block_k % 128 == 0 &&
        p.workspace_bytes <= tight.workspace_limit && plan_certify(p, deep, tight, is));
  p.block_k += 64;
  CHECK(!plan_certify(p, deep, tight, is));
  // One operand already encoded: its bits are kept, the other side gets the rest.
  {
    const ProblemDesc x{500, 400, 300, 0, 0};
    KernelPlan q, r;
    CHECK(plan_select(x, {Accuracy::FastFp64}, is, kSm120, &q) == 0);
    for (int side : {0, 1}) {
      const PreparedBits have{side ? 0 : q.basis_s + 1, side ? 0 : q.qa,
                              side ? q.basis_s + 1 : 0, side ? q.qb : 0};
      CHECK(plan_select_prepared(x, {Accuracy::FastFp64}, is, kSm120, have, &r) == 0 &&
            r.scheme == Scheme::ModularCRT && r.basis_s <= q.basis_s &&
            r.prepared == 1 << side && (side ? r.qb == q.qb : r.qa == q.qa) &&
            r.workspace_bytes < q.workspace_bytes &&
            plan_certify(r, x, {Accuracy::FastFp64}, is) &&
            plan_certify_static(r, x, {Accuracy::FastFp64}));
    }
    // More bits than the encoded planes can carry.
    CHECK(plan_select_prepared(x, {}, is, kSm120, {4, 60, 4, 60}, &r) == 0 &&
          r.scheme == Scheme::Native);
    CHECK(plan_select_prepared(x, {}, is, kSm120, {0, 0, 0, 0}, &r) == 1);
  }
  for (int s = 2; s < basis::kMaxModuli; ++s) // prefix property used above
    CHECK(std::equal(find_basis(s)->moduli, find_basis(s)->moduli + s,
                     find_basis(s + 1)->moduli));
  // Tampered plans are not certified.
  CHECK(plan_select(d, compat, is, kSm120, &p) == 0);
  auto rejects = [&](auto &&edit) {
    KernelPlan q = p;
    edit(q);
    return !plan_certify(q, d, compat, is);
  };
  CHECK(rejects([](KernelPlan &q) { q.basis_s = 2; }));
  CHECK(rejects([](KernelPlan &q) { q.basis_s = 25; }));
  CHECK(rejects([](KernelPlan &q) { q.qa = 128; }));
  CHECK(rejects([](KernelPlan &q) { q.qb = 3; }));
  CHECK(rejects([](KernelPlan &q) { q.chunk[0] = 0; }));
  CHECK(rejects([](KernelPlan &q) { q.chunk[0] += 64; }));
  CHECK(rejects([](KernelPlan &q) { q.workspace_bytes -= 1; }));
  CHECK(rejects([](KernelPlan &q) { q.block_m = 0; }));
  CHECK(rejects([](KernelPlan &q) { q.block_n = 65; }));
  // Invalid arguments.
  const double nan = std::numeric_limits<double>::quiet_NaN();
  CHECK(plan_select(d, {Accuracy::Bounded, nan, 0}, is, kSm120, &p));
  CHECK(plan_select(d, {Accuracy::Bounded, 0, -1}, is, kSm120, &p));
  CHECK(plan_select({0, 1, 1, 0, 0}, compat, is, kSm120, &p));
  CHECK(plan_select(d, compat, is, kSm120, nullptr));
  std::cout << "PASS directed cases\n";
}

// Pairs whose digit product vanishes prove nothing and must be exact.
static void product_bound() {
  for (int64_t k : {int64_t(1), int64_t(8192), int64_t(133152), int64_t(266288),
                    int64_t(266289), int64_t(1) << 24, int64_t(INT32_MAX)}) {
    int64_t top = (1 << product_bits(k)) - 1;
    CHECK(product_bits(k) >= 1 && k <= int64_t(UINT32_MAX) / (top * top));
  }
  CHECK(product_bits(266288) == 7 && product_bits(266289) == 6);
  const Contract compat{Accuracy::NativeCompat};
  const int n = 32;
  ProblemDesc d{n, n, n, 0, 0};
  auto plan = [&](const Pair &p) {
    KernelPlan out;
    CHECK(plan_select(d, compat, problem_stats_host(n, n, n, bits(p.a), bits(p.b)),
                      kSm120, &out) == 0);
    return out;
  };
  // Dense, wide but overlapping: provable only with the lower bound.
  Pair dense{vector<double>(n * n, 1.0), vector<double>(n * n, 1.0)};
  for (int i = 0; i < n; ++i)
    dense.a[size_t(i)] = dense.b[size_t(i * n)] = 0x1p-300;
  CHECK(chosen(d, compat, stats_of(dense, n, n, n)) > basis::kMaxModuli);
  CHECK(plan(dense).scheme == Scheme::ModularCRT);
  // Block diagonal: |A||B| = 0 between blocks. Inexact rows -> native.
  Pair blocks = dense;
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i)
      if ((i < n / 2) != (j < n / 2))
        blocks.a[size_t(j * n + i)] = blocks.b[size_t(j * n + i)] = 0;
  KernelPlan p = plan(blocks);
  CHECK(p.scheme == Scheme::Native &&
        p.fallback_reason == RejectReason::PBasisExhausted);
  // The same pattern with exact rows has zero bounds and is accepted.
  for (auto *v : {&blocks.a, &blocks.b})
    for (double &x : *v)
      x = x != 0 ? 3.0 : 0.0;
  CHECK(plan(blocks).scheme == Scheme::ModularCRT);
  // d is a lower bound that saturates; codes round down and never up.
  std::mt19937_64 rng(44);
  for (int i = 0; i < 200000; ++i) {
    double x = std::ldexp(1 + double(rng() >> 12) * 0x1p-52, int(rng() % 90) - 80);
    int emax = 10, width = 1 + int(rng() % 7), w = int(rng() % 3);
    mpq_class got = product_digit(std::bit_cast<uint64_t>(x), emax, width, w),
              want = scaled(mpq_class(x), width - 1 - emax + 7 * w);
    CHECK(got <= want && got < (1 << width));
    CHECK(got == (1 << width) - 1 || want - got < 1);
    uint32_t sum = uint32_t(rng() >> (32 + rng() % 32));
    uint8_t c = product_code(sum, w);
    CHECK((c == 0) == (sum == 0) && c <= 240);
    if (sum) {
      mpq_class v = scaled(mpq_class(mpz_class(product_value(c))), -2 - 14 * (2 - w));
      CHECK(v <= sum && v * 5 / 4 > sum);
    }
  }
  // Overlap only where the digits truncate to zero: S > 0 but unproven.
  Pair tiny{vector<double>(n * n), vector<double>(n * n)};
  for (int i = 0; i < n; ++i) {
    tiny.a[size_t(i)] = 1.0;                                   // k = 0
    tiny.a[size_t(n + i)] = tiny.b[size_t(i * n + 1)] = 0x1p-200; // k = 1
    tiny.b[size_t(i * n + 2)] = 1.0;                           // k = 2
  }
  CHECK(plan(tiny).scheme == Scheme::Native);
  std::cout << "PASS |A||B| bound: digit widths, block-diagonal, truncated overlap\n";
}

// ADR-0012: accumulator against GMP, then certified split plans executed with
// the host reference and checked against u |A||B| + 1/2 ulp.
static void outlier_split() {
  std::mt19937_64 rng(12);
  auto value = [](const Acc256 &a) {
    mpz_class z;
    mpz_import(z.get_mpz_t(), 4, -1, 8, 0, 0, a.w);
    if (a.w[3] >> 63)
      z -= mpz_class(1) << 256;
    return z;
  };
  for (int it = 0; it < 20000; ++it) {
    Acc256 acc{};
    mpq_class want = 0;
    int unit = int(rng() % 200) - 100;
    for (int i = 0; i < 8; ++i) {
      // Products between 2^(unit - 140) and 2^(unit + 240).
      int e = unit + int(rng() % 380) - 140, ex = int(rng() % 300) - 150;
      double x = std::ldexp(1 + double(rng() >> 12) * 0x1p-52, ex),
             y = std::ldexp(1 + double(rng() >> 12) * 0x1p-52, e - ex);
      x = rng() & 1 ? -x : x;
      acc_add_product(acc, std::bit_cast<uint64_t>(x), std::bit_cast<uint64_t>(y), unit);
      mpq_class p = scaled(mpq_class(x) * mpq_class(y), -unit);
      want += mpq_class(mpz_class(p.get_num() / p.get_den())); // toward zero
    }
    CHECK(mpq_class(value(acc)) == want);
    CHECK(acc_pack(acc, unit) == rounded(value(acc), unit) || value(acc) == 0);
  }
  long plans = 0, rejected = 0, rescued = 0, elements = 0;
  const Contract compat{Accuracy::NativeCompat};
  int seed = 0;
  for (Family f : {Family::Phi, Family::Uniform, Family::Normal, Family::Sparse,
                   Family::Cancel, Family::Subnormal, Family::Zero})
    for (double phi : {4.0, 6.0})
      for (int spikes : {0, 1, 3})
        for (auto sh : {std::array{9, 7, 40}, std::array{33, 20, 200}}) {
          const int m = sh[0], n = sh[1], k = sh[2];
          if (f != Family::Phi && phi != 4)
            continue;
          Pair p = generate(f, m, k, n, uint64_t(1200 + ++seed), phi);
          for (int q = 0; q < spikes; ++q) { // huge isolated entries
            p.a[rng() % p.a.size()] *= 0x1p30;
            p.b[rng() % p.b.size()] *= 0x1p25;
          }
          ProblemDesc d{m, n, k, 0, 0};
          KernelPlan plain, plan;
          CHECK(!plan_select(d, compat, problem_stats_host(m, n, k, bits(p.a), bits(p.b), kAllWindows), kSm120, &plain));
          ProblemStats st = problem_stats_host(m, n, k, bits(p.a), bits(p.b), kAllWindows, kOutliers);
          CHECK(!plan_select(d, compat, st, kSm120, &plan));
          if (plan.scheme == Scheme::Native) {
            ++rejected;
            continue;
          }
          CHECK(plan.outliers == kOutliers && plan.variant == 0);
          ++plans;
          rescued += plain.scheme == Scheme::Native;
          auto T = split_reference(m, n, k, bits(p.a), bits(p.b), kOutliers, plan.qa, plan.qb);
          for (int j = 0; j < n; ++j)
            for (int i = 0; i < m; ++i) {
              mpq_class truth = 0, sum = 0;
              for (int h = 0; h < k; ++h) {
                mpq_class x = mpq_class(p.a[size_t(h) * m + i]) * mpq_class(p.b[size_t(j) * k + h]);
                truth += x;
                sum += abs(x);
              }
              uint64_t t = T[size_t(j) * m + i];
              int e = int((t >> 52) & 2047);
              CHECK(e < 2047);
              CHECK(abs(mpq_class(std::bit_cast<double>(t)) - truth) <=
                    pow2(-53) * sum + pow2(std::max(e, 1) - 1076));
              ++elements;
            }
        }
  CHECK(rescued > 0);
  // A split needs the bits to separate the outliers; 2^600 does not fit.
  Pair far = generate(Family::Uniform, 8, 16, 8, 3);
  far.a[0] = 0x1p600;
  KernelPlan plan;
  CHECK(!plan_select({8, 8, 16, 0, 0}, compat,
                     problem_stats_host(8, 8, 16, bits(far.a), bits(far.b), kAllWindows, kOutliers),
                     kSm120, &plan));
  CHECK(plan.scheme == Scheme::Native);
  std::cout << "PASS outlier split: accumulator 20000 sums; " << plans
            << " certified plans (" << rescued << " unprovable without it), "
            << rejected << " rejected, " << elements
            << " elements vs GMP, 0 counterexamples\n";
}

// ADR-0013: whatever pair_holds accepts is within the contract (against GMP), it accepts
// every pair of a problem that the global check accepts, and the choice of the basis.
static void repairs() {
  const Contract compat{Accuracy::NativeCompat};
  long held = 0, open = 0, implied = 0, zeros = 0, seed = 0;
  for (Family f : {Family::Rare, Family::Phi, Family::Uniform, Family::Sparse, Family::Cancel,
                   Family::Subnormal})
    for (double phi : {4., 70., 1000.})
      for (int outliers : {0, kOutliers}) {
        if ((f == Family::Rare) == (phi == 4) || (f != Family::Rare && phi != 4))
          continue;
        const int m = 24, n = 21, k = 90;
        Pair p = generate(f, m, k, n, uint64_t(1700 + ++seed), phi);
        const ProblemStats st = problem_stats_host(m, n, k, bits(p.a), bits(p.b), kAllWindows, outliers);
        if (outliers && std::max(st.split.gap_a, st.split.gap_b) >= kNoSplit)
          continue;
        vector<VecNorm> na, nb;
        SideStats side;
        side_stats_host(0, m, k, bits(p.a), m, &na);
        side_stats_host(1, k, n, bits(p.b), k, &nb);
        if (outliers) {
          split_host(0, m, k, bits(p.a), m, outliers, na, &side);
          split_host(1, k, n, bits(p.b), k, outliers, nb, &side);
        }
        vector<uint8_t> code(size_t(m * n));
        vector<mpq_class> truth(code.size()), sum(code.size());
        for (int j = 0; j < n; ++j)
          for (int i = 0; i < m; ++i) {
            const size_t at = size_t(j * m + i);
            for (int h = 0; h < k; ++h) {
              mpq_class x = mpq_class(p.a[size_t(h * m + i)]) * mpq_class(p.b[size_t(j * k + h)]);
              truth[at] += x, sum[at] += abs(x);
            }
            for (int w = 0; w < kMaxWindows; ++w) {
              uint32_t g = 0;
              for (int h = 0; h < k; ++h)
                g += uint32_t(product_digit(bits(p.a)[h * m + i], na[size_t(i)].emax, product_bits(k), w)) *
                     product_digit(bits(p.b)[j * k + h], nb[size_t(j)].emax, product_bits(k), w);
              code[at] = std::max(code[at], product_code(g, w));
            }
            if (sum[at] == 0)
              code[at] = kTrueZero, ++zeros;
          }
        RepairBudget q[kMaxBudgets];
        const int number = repair_budgets({m, n, k, 0, 0}, st, q);
        for (int b = 0; b < number; ++b) {
          const int qa = q[b].qa, qb = q[b].qb;
          const bool all = contract_holds(compat, st, k, qa, qb);
          const auto T = split_reference(m, n, k, bits(p.a), bits(p.b), outliers, qa, qb);
          for (int j = 0; j < n; ++j)
            for (int i = 0; i < m; ++i) {
              const size_t at = size_t(j * m + i);
              if (!pair_holds(na[size_t(i)], nb[size_t(j)], code[at], st.product.shift, k, outliers,
                              qa, qb)) {
                CHECK(!all);
                ++open;
                continue;
              }
              const int e = int((T[at] >> 52) & 2047);
              CHECK(e < 2047 && abs(mpq_class(std::bit_cast<double>(T[at])) - truth[at]) <=
                                    pow2(-53) * sum[at] + pow2(std::max(e, 1) - 1076));
              ++held, implied += all;
            }
        }
      }
  CHECK(held > 0 && open > 0 && implied > 0 && zeros > 0);
  // Cheapest basis: a modulus against 1 / 10400 of the elements.
  const ProblemDesc d{4096, 4096, 64, 0, 0};
  const Pair u = generate(Family::Uniform, 8, 64, 8, 5);
  ProblemStats st = problem_stats_host(8, 8, 64, bits(u.a), bits(u.b), kAllWindows);
  RepairBudget q[kMaxBudgets];
  const int number = repair_budgets(d, st, q);
  CHECK(number >= 4);
  vector<uint64_t> failing(size_t(number), UINT64_MAX);
  const int64_t one = d.m * d.n / 10400;
  auto pick = [&](const Contract &c = Contract{Accuracy::NativeCompat}) {
    KernelPlan out;
    CHECK(!plan_select_repaired(d, c, st, kSm120, q, number, failing.data(), &out));
    return out;
  };
  CHECK(pick().fallback_reason == RejectReason::PBasisExhausted);
  failing[size_t(number - 1)] = uint64_t(repair_limit(d.m, d.n)) + 1;
  CHECK(pick().scheme == Scheme::Native);
  --failing[size_t(number - 1)];
  KernelPlan plan = pick();
  CHECK(plan.scheme == Scheme::ModularCRT && plan.basis_s == q[number - 1].s && plan.pairwise &&
        plan.repaired == repair_limit(d.m, d.n));
  CHECK(plan_certify(plan, d, compat, st) && !plan_certify_static(plan, d, compat));
  CHECK(!plan_certify(plan, d, Contract{Accuracy::FastFp64}, st));
  failing[size_t(number - 1)] = 0;
  failing[size_t(number - 2)] = uint64_t(one / 2);
  CHECK(pick().basis_s == q[number - 2].s);
  failing[size_t(number - 2)] = uint64_t(one * 2);
  CHECK(pick().basis_s == q[number - 1].s && pick().repaired == 0);
  Contract tight = compat;
  tight.workspace_limit = 1;
  CHECK(pick(tight).fallback_reason == RejectReason::Workspace);
  std::cout << "PASS repairs: " << held << " accepted pairs vs GMP, 0 counterexamples (" << implied
            << " implied by the global check), " << open << " left open, " << zeros << " true zeros\n";
}

// Sums of quantized products never exceed sum_length 2^(qa + qb): GMP, all families; and the
// condition saves moduli where few elements are large.
static void sum_lengths() {
  long sums = 0, shorter = 0;
  int fi = 0;
  for (Family f : {Family::Uniform, Family::Normal, Family::Phi, Family::Phi, Family::Scaled, Family::Sparse,
                   Family::Cancel, Family::Tie, Family::RankDef, Family::Zero, Family::Subnormal}) {
    const int m = 9, n = 7, k = 128;
    const Pair p = generate(f, m, k, n, 77 + fi, fi == 2 ? 2 : 4);
    ++fi;
    const ProblemStats st = stats_of(p, m, n, k);
    for (int q : {1, 2, 5, 20, 53, 60}) {
      const int64_t L = sum_length(st, k, q, q + 1);
      CHECK(L >= 1 && L <= k);
      shorter += L < k;
      // X and Y with the scales of L2, from the reference (the basis does not matter).
      vector<uint64_t> C(size_t(m) * n);
      RefDebug d;
      if (gemm_with_budget({q, q + 1, true}, *find_basis(24), m, n, k, p.a.data(), m, p.b.data(), k,
                           C.data(), m, &d) != RefStatus::Ok)
        continue;
      auto big = [](const Integer<4> &x) {
        mpz_class z;
        mpz_import(z.get_mpz_t(), 4, -1, 4, 0, 0, x.limb);
        return z;
      };
      const mpz_class most = mpz_class(L) << (2 * q + 1);
      for (int i = 0; i < m; ++i)
        for (int j = 0; j < n; ++j) {
          mpz_class sum = 0;
          for (int h = 0; h < k; ++h)
            sum += big(d.X[size_t(i + h * m)]) * big(d.Y[size_t(h + j * k)]); // magnitudes
          CHECK(sum <= most);
          ++sums;
        }
    }
  }
  CHECK(shorter > 0);
  for (int s : {2, 8, 16, 24})
    for (int64_t k : {1, 100, 4096}) {
      const basis::Table &t = *find_basis(s);
      const BitBudget q = plan_bits(t, k);
      if (!q.ok)
        continue;
      CHECK(longest_sum(t, q.qa + q.qb, k) == k);
      const int64_t more = longest_sum(t, q.qa + q.qb + 1, k);
      CHECK(more < k); // one bit more is too much for K, but not for `more`
      uint32_t u[basis::kMaxLimbs]{}, one[basis::kMaxLimbs]{1};
      u[(q.qa + q.qb + 1) / 32] = 1u << ((q.qa + q.qb + 1) % 32);
      CHECK((!more || certify(t, more, u, one, basis::kMaxLimbs, 1).unique_crt) &&
            !certify(t, more + 1, u, one, basis::kMaxLimbs, 1).unique_crt);
    }
  std::cout << "PASS sum_length: " << sums << " sums vs GMP, " << shorter << " shorter than K\n";
}

static void serialization() {
  std::mt19937_64 rng(3);
  uint8_t buf[256];
  for (int it = 0; it < 1000; ++it) {
    KernelPlan p{}, q{};
    p.scheme = Scheme(rng() % 3);
    p.fallback_reason = RejectReason(rng() % 7);
    for (int32_t *f : {&p.arch, &p.basis_s, &p.tile_m, &p.tile_n, &p.tile_k,
                       &p.stages, &p.modulus_group, &p.qa, &p.qb, &p.variant})
      *f = int32_t(rng());
    for (auto &c : p.chunk)
      c = int32_t(rng());
    p.workspace_bytes = rng();
    p.block_m = int64_t(rng());
    p.block_n = int64_t(rng());
    p.outliers = int32_t(rng());
    p.strassen = int32_t(rng());
    p.block_k = int64_t(rng());
    p.windows = uint32_t(rng());
    p.prepared = int32_t(rng());
    p.pairwise = int32_t(rng());
    p.repaired = int64_t(rng());
    p.scaled_k = int64_t(rng());
    p.sum_length = int64_t(rng());
    size_t n = plan_serialize(p, buf, sizeof buf);
    CHECK(n <= sizeof buf && plan_deserialize(buf, n, &q) == 0);
    CHECK(p.scheme == q.scheme && p.fallback_reason == q.fallback_reason &&
          p.arch == q.arch && p.basis_s == q.basis_s && p.tile_m == q.tile_m &&
          p.tile_n == q.tile_n && p.tile_k == q.tile_k &&
          p.stages == q.stages && p.modulus_group == q.modulus_group &&
          p.qa == q.qa && p.qb == q.qb && p.variant == q.variant &&
          p.workspace_bytes == q.workspace_bytes && p.block_m == q.block_m &&
          p.block_n == q.block_n && p.outliers == q.outliers &&
          p.strassen == q.strassen && p.block_k == q.block_k &&
          p.windows == q.windows && p.prepared == q.prepared &&
          p.pairwise == q.pairwise && p.repaired == q.repaired && p.scaled_k == q.scaled_k &&
          p.sum_length == q.sum_length &&
          std::equal(p.chunk, p.chunk + basis::kMaxModuli, q.chunk));
    if (it)
      continue;
    for (size_t len = 0; len < n; ++len) {
      vector<uint8_t> cut(buf, buf + len); // exact size: ASan sees overreads
      CHECK(plan_deserialize(cut.data(), len, &q) == 1);
    }
    uint8_t small[8] = {};
    CHECK(plan_serialize(p, small, sizeof small) == n && !small[0]);
    ++buf[4];
    CHECK(plan_deserialize(buf, n, &q) == 2);
    --buf[4];
    ++buf[0];
    CHECK(plan_deserialize(buf, n, &q) == 1);
  }
  std::cout << "PASS serialization: 1000 round trips, truncation, version\n";
}

static void cache() {
  PlanCache pc;
  const Contract compat{Accuracy::NativeCompat}, fast{Accuracy::FastFp64};
  Pair u = generate(Family::Uniform, 64, 64, 64, 1);
  ProblemDesc d{64, 64, 64, 0, 0};
  ProblemStats good = stats_of(u, 64, 64, 64);
  KernelPlan p, q;
  CHECK(pc.select(d, compat, good, kSm120, &p) == 0 && pc.misses == 1);
  CHECK(pc.select(d, compat, good, kSm120, &q) == 0 && pc.hits == 1);
  CHECK(p.scheme == Scheme::ModularCRT && same(p, q));
  // Same shape, one row now spans a huge range: the old plan must not survive.
  Pair v = u;
  v.a[0] = 0x1p300;
  v.a[64] = 0x1p-300;
  ProblemStats wide = stats_of(v, 64, 64, 64);
  CHECK(!plan_certify(p, d, compat, wide));
  CHECK(pc.select(d, compat, wide, kSm120, &q) == 0);
  CHECK(q.scheme == Scheme::Native);
  // Identical key, only the uncached norms change: the certificate decides.
  ProblemStats k1 = stats_of(generate(Family::Phi, 64, 64, 64, 2, 4), 64, 64, 64);
  ProblemStats k2 = k1;
  k2.a.ratio = k2.b.ratio = uint64_t(1) << 32; // cheapest possible norms
  k1.a.ratio = k1.b.ratio = uint64_t(64) << 32;
  int differ = 0;
  for (int64_t k = 33; k < 64; ++k)
    for (auto *st : {&k1, &k2, &k1}) {
      ProblemDesc e{64, 64, k, 0, 0};
      CHECK(pc.select(e, fast, *st, kSm120, &p) == 0);
      CHECK(plan_select(e, fast, *st, kSm120, &q) == 0);
      CHECK(same(p, q));
      differ += st == &k2 && q.basis_s != chosen(e, fast, k1);
    }
  CHECK(differ);
  std::cout << "PASS cache: " << pc.hits << " hits, " << pc.misses
            << " misses, always equal to a fresh search\n";
}

static void tuning() {
  const char *path = "planner_tuning.txt";
  auto load = [&](const std::string &text, Tuning *t) {
    std::ofstream(path) << text;
    return tuning_load(path, t);
  };
  const std::string head = "residuum-tuning 1\ndevice Some GPU 1\nversion 0.0.0\n";
  Tuning t;
  CHECK(!load(head + "# x\n\nours_ms 0.1 2e-3 0\nnative_ms 0.01 1e-3\n", &t));
  CHECK(t.device == "Some GPU 1" && t.version == "0.0.0" && t.ours[0] == .1 &&
        t.ours[1] == 2e-3 && t.ours[2] == 0 && t.native[0] == .01 && t.native[1] == 1e-3);
  // 0.01 + 1e-3 b mnk < 0.1 + 2e-3 b (m + n) k: k = 1, b mn - 2 b (m + n) < 90
  const Contract compat, fast{Accuracy::FastFp64};
  CHECK(small_problem(t, {13, 9, 1, 0, 1}, compat) && !small_problem(t, {4, 100, 1, 0, 0}, compat));
  CHECK(small_problem(t, {5, 20, 1, 0, 0}, compat) && !small_problem(t, {5, 20, 1, 0, 0}, compat, 2));
  CHECK(!small_problem(t, {13, 9, 1, 0, 1}, fast) &&
        !small_problem(t, {13, 9, 1, 0, 1}, {Accuracy::Bounded, 1, 1}));
  CHECK(!small_problem(t, {1 << 30, 1 << 30, 1 << 30, 0, 0}, compat, 1 << 30));
  // (0.01 + 1e-3 mnk - 2e-3 (m + n) k) / 0.1 calls fit, one of them has failed already.
  CHECK(scaled_panels_worth(t, {10, 10, 10, 0, 0}) == 5 && scaled_panels_worth(t, {4, 100, 1, 0, 0}) == 1 &&
        scaled_panels_worth(t, {13, 9, 1, 0, 1}) == 0);
  CHECK(scaled_panels_worth(t, {1 << 30, 1 << 30, 1 << 30, 0, 0}) == 1000000);
  for (const char *bad : {"", "ours_ms 1 2 3\n", "ours_ms 1 2 3\nnative_ms 1\n",
                          "ours_ms 1 2 3\nnative_ms 1 2 3\n", "ours_ms 1 2 3\nnative_ms 1 -2\n",
                          "ours_ms 1 2 inf\nnative_ms 1 2\n", "ours_ms 1 2 3\nnative_ms 1 2\nmore 1\n"})
    CHECK(load(head + bad, &t) == 2 && t.ours[0] == .1);
  CHECK(load("residuum-tuning 2\nours_ms 1 2 3\nnative_ms 1 2\n", &t) == 2);
  std::remove(path);
  CHECK(tuning_load(path, &t) == 1);
  std::cout << "PASS tuning file: format, decisions, native only for NativeCompat\n";
}

int main() {
  soundness();
  directed_rounding();
  monotone();
  directed_cases();
  product_bound();
  outlier_split();
  repairs();
  sum_lengths();
  serialization();
  cache();
  tuning();
}
