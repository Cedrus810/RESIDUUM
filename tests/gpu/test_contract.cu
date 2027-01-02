// B-book Task 18 on the device: the GPU statistics equal the host
// specification field by field, and contract-mode dgemm is bit-identical to
// the CPU reference at the planner's (s, qA, qB), for V0 and V1.
#include "common/exact_acc.h"
#include "common/generators.h"
#include "common/split_reference.h"
#include "dgemm_test_util.h"
#include "dispatcher/features/product_stats.h"
#include "kernels/sm120/int8_gemm/modgemm_tma.cuh"
#include "dispatcher/features/scan_stats.h"
#include <tuple>
using namespace residuum;
using namespace residuum::dispatch;
using residuum::test::Family;
using residuum::test::generate;

static void expect_side(const SideStats &g, const SideStats &h) {
  REQUIRE(g.nonfinite == h.nonfinite);
  if (h.nonfinite)
    return;
  REQUIRE(g.nonzero == h.nonzero && g.need_bits == h.need_bits &&
          g.emax == h.emax && g.inf_min == h.inf_min && g.l1_min == h.l1_min &&
          g.ratio == h.ratio && g.l1_max.m == h.l1_max.m &&
          g.l1_max.e == h.l1_max.e);
}
static void check_side(int which, const HostMat &x) {
  int64_t count = which ? x.cols : x.rows;
  DevBuf d(x.bits, 1);
  VecNorm *norms;
  SideStats *out, got;
  int32_t *exp;
  CUDA_OK(cudaMalloc(&norms, size_t(count) * sizeof(VecNorm)));
  CUDA_OK(cudaMalloc(&exp, size_t(count) * sizeof(int32_t)));
  CUDA_OK(cudaMalloc(&out, sizeof(SideStats)));
  VecNorm *parts;
  CUDA_OK(cudaMalloc(&parts, size_t(row_parts(x.rows, x.cols)) * sizeof(VecNorm)));
  REQUIRE(scan_side_stats(nullptr, which, x.rows, x.cols, d.ptr, x.ld, norms, out,
                          parts) == 0);
  CUDA_OK(cudaFree(parts));
  CUDA_OK(cudaMemcpy(&got, out, sizeof got, cudaMemcpyDeviceToHost));
  SideStats want =
      side_stats_host(which, x.rows, x.cols, x.bits.data(), x.ld);
  expect_side(got, want);
  if (!want.nonfinite)
    for (int q : {1, 30, 53, 90, 127}) {
      REQUIRE(vector_exponents(nullptr, count, norms, q, exp) == 0);
      std::vector<int32_t> e(static_cast<size_t>(count));
      CUDA_OK(cudaMemcpy(e.data(), exp, e.size() * 4, cudaMemcpyDeviceToHost));
      for (int64_t v = 0; v < count; ++v) {
        VecStats st{};
        for (int64_t h = 0; h < (which ? x.rows : x.cols); ++h)
          stats_accumulate(st, std::bit_cast<uint64_t>(which ? x.get(h, v)
                                                             : x.get(v, h)));
        bool exact;
        REQUIRE(e[size_t(v)] == scale_exponent(st, q, &exact));
      }
    }
  cudaFree(norms);
  cudaFree(exp);
  cudaFree(out);
}

struct Gen {
  Family f;
  double phi;
};
static const Gen kGens[] = {
    {Family::Uniform, 1},   {Family::Phi, 2},       {Family::Phi, 4},
    {Family::Scaled, 1},    {Family::Cancel, 1},    {Family::Sparse, 1},
    {Family::Normal, 1},    {Family::Zero, 1},      {Family::MinNormal, 1},
    {Family::Subnormal, 1}, {Family::NearOverflow, 1}, {Family::Rare, 70}, {Family::Rare, 1000}};

static void test_stats() {
  int count = 0;
  const int shapes[][2] = {{1, 2}, {5, 254}, {255, 256}, {257, 258}, {300, 1000}};
  for (auto &g : kGens)
    for (auto &sh : shapes) {
      auto p = generate(g.f, sh[0], sh[1], 3, 181 + count, g.phi);
      for (int which : {0, 1}) {
        HostMat x = store(p.a, sh[0], sh[1], which, 7);
        check_side(which, x);
        x.set(x.rows - 1, x.cols - 1, which ? INFINITY : NAN);
        check_side(which, x);
        count += 2;
      }
    }
  // Long vectors: the 64-bit sums carry past 2^32 many times.
  auto p = generate(Family::Uniform, 3, 300000, 1, 9);
  for (int which : {0, 1})
    check_side(which, store(p.a, 3, 300000, which, 1));
  printf("PASS GPU statistics == host specification (%d matrices)\n",
         count + 2);
}

static void check_product(const std::vector<double> &a, const std::vector<double> &b,
                          int m, int n, int k, bool ta, bool tb) {
  HostMat A = store(a, m, k, ta, 3), B = store(b, k, n, tb, 1);
  DevBuf dA(A.bits, 1), dB(B.bits, 1);
  VecNorm *na, *nb;
  SideStats *side;
  ProductStats *out, g;
  void *scratch;
  CUDA_OK(cudaMalloc(&na, size_t(m) * sizeof(VecNorm)));
  CUDA_OK(cudaMalloc(&nb, size_t(n) * sizeof(VecNorm)));
  CUDA_OK(cudaMalloc(&side, sizeof(SideStats)));
  CUDA_OK(cudaMalloc(&out, sizeof(ProductStats)));
  CUDA_OK(cudaMalloc(&scratch, size_t(product_scratch_bytes(m, n, k))));
  VecNorm *parts;
  CUDA_OK(cudaMalloc(&parts, size_t(std::max(row_parts(A.rows, A.cols), row_parts(B.rows, B.cols))) * sizeof(VecNorm)));
  REQUIRE(!scan_side_stats(nullptr, ta, A.rows, A.cols, dA.ptr, A.ld, na, side, parts));
  REQUIRE(!scan_side_stats(nullptr, !tb, B.rows, B.cols, dB.ptr, B.ld, nb, side, parts));
  for (int first = 0; first < kMaxWindows; ++first) {
  uint32_t used = 0;
  for (int i = 0; i < kMaxWindows; ++i) { // windows accumulate, any order
  const int w = (first + i) % kMaxWindows;
  REQUIRE(!scan_product_stats(nullptr, ta, tb, m, n, k, dA.ptr, A.ld, dB.ptr,
                              B.ld, na, nb, w, used, scratch, out));
  used |= 1u << w;
  CUDA_OK(cudaMemcpy(&g, out, sizeof g, cudaMemcpyDeviceToHost));
  const ProductStats h =
      problem_stats_host(m, n, k, reinterpret_cast<const uint64_t *>(a.data()),
                         reinterpret_cast<const uint64_t *>(b.data()), used)
          .product;
  REQUIRE(g.windows == h.windows && g.shift == h.shift && g.g_min == h.g_min &&
          g.zero_pairs == h.zero_pairs &&
          g.need0_a == h.need0_a && g.need0_b == h.need0_b);
  // Both round the same quotients up; the host adds three float steps.
  REQUIRE(g.ratio_a <= h.ratio_a && g.ratio_a >= h.ratio_a * (1 - 1e-6f));
  REQUIRE(g.ratio_b <= h.ratio_b && g.ratio_b >= h.ratio_b * (1 - 1e-6f));
  }
  }
  for (void *p : {(void *)na, (void *)nb, (void *)side, (void *)out, (void *)parts, scratch})
    cudaFree(p);
}
static void test_product(bool small) {
  const int shapes[][3] = {{1, 1, 2}, {65, 130, 64}, {257, 129, 130}, {300, 40, 1000}};
  int count = 0;
  for (auto &g : kGens)
    for (auto &sh : shapes) {
      if (++count, small && count % 5)
        continue;
      auto p = generate(g.f, sh[0], sh[2], sh[1], uint64_t(1900 + count), g.phi);
      check_product(p.a, p.b, sh[0], sh[1], sh[2], count & 1, count & 2);
    }
  if (!small)
    for (int k : {140000, 266288, 266289, 600000}) { // sums beyond 2^31, 6 bits
      std::vector<double> x(size_t(3 * k), 0x1.fffffp0), y(size_t(2 * k), -0x1.fffffp0);
      check_product(x, y, 3, 2, k, false, true);
      ++count;
    }
  printf("PASS GPU |A||B| bound == host specification (%d products)\n", count);
}

// |T - AB| <= u |A||B| + half an ulp of T, exactly.
static void check_exact(const std::vector<double> &a, const std::vector<double> &b, int m, int n,
                        int k, const std::vector<uint64_t> &T) {
  using residuum::test::ExactAcc;
  ExactAcc pos, neg;
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < m; ++i) {
      pos.clear(), neg.clear();
      for (int h = 0; h < k; ++h) {
        const double x = a[size_t(i + h * m)], y = b[size_t(h + j * k)];
        (std::signbit(x) != std::signbit(y) ? neg : pos).add(x, y);
      }
      const double t = std::bit_cast<double>(T[size_t(i + j * m)]);
      if (!std::isfinite(t)) { // only where AB, give or take the bound, rounds beyond the range
        const __float128 sum = pos.value() + neg.value(), T128 = pos.value() - neg.value(),
                         edge = __float128(0x1p1023) * 2 - 0x1p970;
        REQUIRE(!std::isnan(t) && (t > 0 ? T128 : -T128) + sum * 0x1p-53 * (1 + __float128(0x1p-50)) >= edge);
        continue;
      }
      const __float128 half = __float128(std::nextafter(std::fabs(t), INFINITY) - std::fabs(t)) / 2;
      REQUIRE(ExactAcc::error(pos, neg, t) <=
              ((pos.value() + neg.value()) * 0x1p-53 + half) * (1 + __float128(0x1p-100)));
    }
}

// The device sample against a binary64 evaluation of its definition.
static void test_sample(bool small) {
  const int shapes[][3] = {{1, 1, 2}, {5, 200, 64}, {128, 129, 130}, {700, 300, 333}};
  int checked = 0;
  for (auto &sh : shapes)
    for (double phi : {0., 2., 4.})
      for (int op = 0; op < (small ? 1 : 4); ++op) {
        const int m = sh[0], n = sh[1], k = sh[2], ta = op & 1, tb = op >> 1;
        std::mt19937_64 rng(uint64_t(97 + m + op));
        std::normal_distribution<double> g;
        HostMat A(ta ? k : m, ta ? m : k, (ta ? k : m) + 1, kCanary), B(tb ? n : k, tb ? k : n, (tb ? n : k) + 3, kCanary);
        for (HostMat *x : {&A, &B})
          for (int j = 0; j < x->cols; ++j)
            for (int i = 0; i < x->rows; ++i)
              x->set(i, j, g(rng) * std::exp(phi * g(rng)));
        DevBuf dA(A.bits, 1), dB(B.bits, 1);
        std::vector<VecNorm> na, nb;
        side_stats_host(ta, A.rows, A.cols, A.bits.data(), A.ld, &na);
        side_stats_host(!tb, B.rows, B.cols, B.bits.data(), B.ld, &nb);
        VecNorm *norms;
        ErrorSample *out, got;
        void *scratch;
        CUDA_OK(cudaMalloc(&norms, (na.size() + nb.size()) * sizeof(VecNorm)));
        CUDA_OK(cudaMalloc(&out, sizeof got));
        CUDA_OK(cudaMalloc(&scratch, size_t(error_sample_bytes(m, n, k))));
        CUDA_OK(cudaMemcpy(norms, na.data(), na.size() * sizeof(VecNorm), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(norms + na.size(), nb.data(), nb.size() * sizeof(VecNorm), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemset(out, 0, sizeof got));
        REQUIRE(!scan_error_sample(nullptr, ta, tb, m, n, k, dA.ptr, A.ld, dB.ptr, B.ld, norms, norms + na.size(), scratch, out));
        CUDA_OK(cudaMemcpy(&got, out, sizeof got, cudaMemcpyDeviceToHost));
        cudaFree(norms), cudaFree(out), cudaFree(scratch);
        const int rows = std::min(m, kSamples), cols = std::min(n, kSamples);
        double a = 0, b = 0;
        int64_t last = -1;
        for (int v = 0; v < rows; ++v) { // distinct, ascending, in range
          REQUIRE(sample_vector(m, v) > last && sample_vector(m, v) < m);
          last = sample_vector(m, v);
        }
        for (int v = 0; v < rows; ++v)
          for (int w = 0; w < cols; ++w) {
            const int64_t i = sample_vector(m, v), j = sample_vector(n, w);
            double t2 = 0, a2 = 0, b2 = 0;
            for (int h = 0; h < k; ++h) {
              const double x = std::ldexp(std::fabs(ta ? A.get(h, i) : A.get(i, h)), -na[size_t(i)].emax),
                           y = std::ldexp(std::fabs(tb ? B.get(j, h) : B.get(h, j)), -nb[size_t(j)].emax);
              t2 += x * y * x * y, a2 += x * x, b2 += y * y;
            }
            a = std::max(a, b2 / (k * t2)), b = std::max(b, a2 / (k * t2));
          }
        auto close = [](double x, double y) { return std::fabs(x - y) <= 1e-3 * y; }; // K <= 333 FP32 sums
        REQUIRE(got.pairs == uint32_t(rows * cols) && !got.unresolved);
        REQUIRE(close(got.noise_a, a) && close(got.noise_b, b));
        ++checked;
      }
  printf("PASS error sample == host definition: %d problems\n", checked);
}

static const Contract kContracts[] = {{Accuracy::NativeCompat},
                                      {Accuracy::FastFp64},
                                      {Accuracy::Bounded, 0, 1e-12},
                                      {Accuracy::Bounded, 1e-9, 0},
                                      {Accuracy::NativeLevel},
                                      {Accuracy::FixedModuli, 0, 0, 0, false, 15}};

static void test_driver(bool small) {
  const int shapes[][3] = {{1, 1, 2}, {33, 65, 64}, {129, 64, 130}, {64, 129, 258}};
  const char ops[][2] = {{'N', 'N'}, {'T', 'N'}, {'N', 'T'}, {'T', 'T'}};
  const double ab[][2] = {{1, 0}, {0.3, -1.7}};
  int ok[4]{}, rejected = 0, split = 0, pairwise = 0, by_blocks = 0;
  long long repaired = 0;
  int by_s[basis::kMaxModuli + 1]{}, by_sample = 0;
  M1Workspace ws; // reused across bases, shapes and variants
  PlanCache cache;
  std::mt19937_64 rng(1812);
  std::uniform_real_distribution<double> u(-1, 1);
  int it = 0;
  for (auto &g : kGens)
    for (auto &sh : shapes)
      for (auto &c0 : kContracts) {
        ++it;
        if (small && it % 7)
          continue;
        auto &op = ops[it % 4];
        auto &sc = ab[it / 4 % 2];
        int m = sh[0], n = sh[1], k = sh[2];
        auto p = generate(g.f, m, k, n, 1800 + it, g.phi);
        HostMat A = store(p.a, m, k, op_is_t(op[0]), 1);
        HostMat B = store(p.b, k, n, op_is_t(op[1]), 3);
        HostMat C(m, n, m + 2, kCanary);
        for (int j = 0; j < n; ++j)
          for (int i = 0; i < m; ++i)
            C.set(i, j, u(rng));
        Contract c = c0;
        for (int path : {0, 1, 2, 3}) { // V0, V1, Strassen, K panels
          const int variant = path == 1;
          DevBuf dA(A.bits, 1), dB(B.bits, 1), dC(C.bits, 1);
          DgemmPlan plan;
          plan.contract = &c;
          plan.cache = &cache;
          plan.variant = M1Variant(variant);
          plan.strassen = path == 2;
          plan.panel_k = path == 3 ? 128 : 0;
          DgemmDiag diag;
          int rc = dgemm(nullptr, plan, op[0], op[1], m, n, k, sc[0], dA.ptr,
                         A.ld, dB.ptr, B.ld, sc[1], dC.ptr, C.ld, &diag, &ws);
          CUDA_OK(cudaDeviceSynchronize());
          const KernelPlan kp = diag.kernel_plan; // diag is used again below
          if (rc != int(M1Status::Ok)) {
            REQUIRE(rc == int(M1Status::PlanRejected));
            REQUIRE(kp.scheme == Scheme::Native &&
                    kp.fallback_reason == RejectReason::PBasisExhausted);
            compare_c(dC.read(), C.bits, "rejected", m, n, k);
            ++rejected;
            break;
          }
          REQUIRE(kp.scheme == Scheme::ModularCRT && kp.variant == variant);
          REQUIRE(diag.stages.workspace_bytes == kp.workspace_bytes);
          const ProblemDesc desc{m, n, k, op_is_t(op[0]), op_is_t(op[1])};
          const bool fixed_cs = c.accuracy == Accuracy::FixedModuli && path != 1 && path != 3;
          const bool level = c.accuracy == Accuracy::NativeLevel && plan_certify(kp, desc, c, diag.stats);
          REQUIRE(fixed_cs || level || plan_certify(kp, desc, proved(c), diag.stats)); // the sample, or the proof
          REQUIRE(c.accuracy != Accuracy::FixedModuli || kp.basis_s == 15);
          by_sample += level;
          if (kp.pairwise) { // has its own proof: T exactly, then the epilogue of T
            DevBuf dT(std::vector<uint64_t>(size_t(m) * size_t(n)), 1);
            REQUIRE(!dgemm(nullptr, plan, op[0], op[1], m, n, k, 1, dA.ptr, A.ld, dB.ptr, B.ld, 0,
                           dT.ptr, m, &diag, &ws));
            CUDA_OK(cudaDeviceSynchronize());
            REQUIRE(diag.kernel_plan.repaired == kp.repaired);
            const auto T = dT.read();
            check_exact(p.a, p.b, m, n, k, T);
            auto want = C.bits;
            const Epilogue e = make_epilogue(sc[0], sc[1]);
            for (int j = 0; j < n; ++j)
              for (int i = 0; i < m; ++i) {
                uint64_t &x = want[size_t(i + j * C.ld)];
                x = epilogue_apply_host(e, T[size_t(i + j * m)], x);
              }
            compare_c(dC.read(), want, "pairwise", m, n, k);
            ++pairwise, repaired += kp.repaired;
            // The same bits in blocks.
            Contract tight = c;
            tight.workspace_limit = kp.workspace_bytes * 9 / 10;
            plan.contract = &tight;
            DevBuf dD(C.bits, 1);
            const int rc2 = dgemm(nullptr, plan, op[0], op[1], m, n, k, sc[0], dA.ptr, A.ld, dB.ptr,
                                  B.ld, sc[1], dD.ptr, C.ld, &diag, &ws);
            CUDA_OK(cudaDeviceSynchronize());
            if (!rc2 && diag.kernel_plan.pairwise && diag.kernel_plan.basis_s == kp.basis_s) {
              compare_c(dD.read(), want, "pairwise in blocks", m, n, k);
              by_blocks += diag.kernel_plan.block_m < m || diag.kernel_plan.block_n < n;
            }
            continue;
          }
          if (kp.outliers) { // checked against its own reference in test_split
            ++split;
            continue;
          }
          REQUIRE(kp.strassen == (path == 2) &&
                  kp.block_k == (path == 3 ? std::min(k, 128) : k));
          if (fixed_cs || kp.cs_scaling) {
            const auto got = dC.read();
            for (int j = 0; j < n; ++j)
              for (int i = 0; i < m; ++i)
                REQUIRE(arith::classify(got[size_t(i + j * C.ld)]) != arith::FpClass::NaN);
            ++ok[path];
            ++by_s[kp.basis_s];
            continue;
          }
          DgemmPlan fixed{M1Variant::V0, kp.basis_s, kp.qa, kp.qb};
          compare_c(dC.read(),
                    expected_c(fixed, op[0], op[1], m, n, k, sc[0], A, B, sc[1],
                               C),
                    "contract", m, n, k);
          ++ok[path];
          ++by_s[kp.basis_s];
        }
      }
  REQUIRE(small || (pairwise > 0 && repaired > 0 && by_sample > 0));
  printf("PASS native level: %d plans from the sample\n", by_sample);
  printf("PASS proof by element: %d calls within the exact bound, %lld elements repaired, %d also in "
         "blocks\n", pairwise, repaired, by_blocks);
  printf("PASS contract mode bit-identical to the CPU reference: %d V0, %d V1, %d Strassen, %d K panels; "
         "%d rejected with C unchanged; %d split; cache %lld hits\n  bases:",
         ok[0], ok[1], ok[2], ok[3], rejected, split, (long long)cache.hits);
  for (int s = 2; s <= basis::kMaxModuli; ++s)
    if (by_s[s])
      printf(" s%d x%d", s, by_s[s]);
  printf("\n");
}

// The planner may pick any generated basis, so every one runs on the device.
static void test_all_bases() {
  std::mt19937_64 rng(1824);
  int count = 0;
  for (int s = 2; s <= basis::kMaxModuli; ++s)
    for (const PathCase &var : kPaths)
      for (Dist d : {Dist::Uniform, Dist::Phi4}) {
        HostMat A(65, 66, 65, kQnan), B(66, 33, 67, kQnan), C(65, 33, 66, kCanary);
        fill(A, d, rng);
        fill(B, d, rng);
        if (!plan_bits(*find_basis(s), 66).ok)
          continue;
        REQUIRE(run_and_check(var.plan(s), 'N', 'N', 65, 33, 66, 1.0,
                              A, B, 0.0, C, 0, "basis") == int(M1Status::Ok));
        ++count;
      }
  printf("PASS bases s = 2..24, V0, V1, Strassen and K panels (%d cases)\n", count);
}

// Outlier path end to end against the host reference of ADR-0012.
static void test_split(bool small) {
  const int shapes[][3] = {{33, 65, 200}, {130, 40, 300}, {257, 129, 130}, {15, 17, 1000}};
  const char ops[][2] = {{'N', 'N'}, {'T', 'N'}, {'N', 'T'}, {'T', 'T'}};
  const double ab[][2] = {{1, 0}, {-2.5, 0}, {0.3, -1.7}};
  int count = 0, native = 0, blocks = 0;
  long long outliers = 0;
  for (auto &sh : shapes)
    for (auto &op : ops)
      for (int kind = 0; kind < 3; ++kind) {
        if (small && (sh[0] != 33 || kind == 2))
          continue;
        const int m = sh[0], n = sh[1], k = sh[2];
        auto p = generate(kind == 2 ? Family::Sparse : Family::Phi, m, k, n,
                          uint64_t(3000 + count), kind == 1 ? 7 : 5);
        std::mt19937_64 rng(uint64_t(4000 + count));
        for (int q = 0; q < 6; ++q) { // spikes, some of them facing each other
          p.a[rng() % p.a.size()] *= 0x1p40;
          p.b[rng() % p.b.size()] *= -0x1p37;
        }
        HostMat A = store(p.a, m, k, op_is_t(op[0]), 1);
        HostMat B = store(p.b, k, n, op_is_t(op[1]), 3);
        HostMat C(m, n, m + 2, kCanary);
        std::uniform_real_distribution<double> u(-1, 1);
        for (int j = 0; j < n; ++j)
          for (int i = 0; i < m; ++i)
            C.set(i, j, u(rng));
        auto &sc = ab[count % 3];
        const Contract unlimited;
        uint64_t limit = 0;
        for (int round = 0; round < 2; ++round) {
          Contract c = unlimited;
          c.workspace_limit = limit;
          DevBuf dA(A.bits, 1), dB(B.bits, 1), dC(C.bits, 1);
          DgemmPlan plan;
          plan.contract = &c;
          DgemmDiag diag;
          int rc = dgemm(nullptr, plan, op[0], op[1], m, n, k, sc[0], dA.ptr,
                         A.ld, dB.ptr, B.ld, sc[1], dC.ptr, C.ld, &diag);
          CUDA_OK(cudaDeviceSynchronize());
          if (rc) {
            REQUIRE(rc == int(M1Status::PlanRejected));
            compare_c(dC.read(), C.bits, "split rejected", m, n, k);
            native += !round;
            break;
          }
          const KernelPlan &kp = diag.kernel_plan;
          if (!kp.outliers)
            break; // provable without a split: covered by test_driver
          const auto *ab_ = reinterpret_cast<const uint64_t *>(p.a.data());
          const auto *bb = reinterpret_cast<const uint64_t *>(p.b.data());
          const ProblemStats h = problem_stats_host(
              m, n, k, ab_, bb, diag.stats.product.windows, kp.outliers);
          expect_side(diag.stats.a, h.a);
          expect_side(diag.stats.b, h.b);
          REQUIRE(diag.stats.split.gap_a == h.split.gap_a &&
                  diag.stats.split.gap_b == h.split.gap_b &&
                  diag.stats.product.g_min == h.product.g_min);
          auto T = residuum::test::split_reference(m, n, k, ab_, bb, kp.outliers,
                                                   kp.qa, kp.qb);
          auto want = C.bits;
          Epilogue e = make_epilogue(sc[0], sc[1]);
          for (int j = 0; j < n; ++j)
            for (int i = 0; i < m; ++i) {
              uint64_t &d = want[size_t(i + j * C.ld)];
              d = epilogue_apply_host(e, T[size_t(i + j * m)], d);
            }
          compare_c(dC.read(), want, "split", m, n, k);
          if (round)
            blocks += kp.block_m < m || kp.block_n < n;
          else
            ++outliers;
          limit = kp.workspace_bytes * 9 / 10;
        }
        ++count;
      }
  REQUIRE(outliers > 0 && (small || blocks > 0));
  printf("PASS outlier split bit-identical to the host reference: %lld problems "
         "(%d also in blocks), %d of %d not provable\n",
         outliers, blocks, native, count);
}

// Repairs (ADR-0013) at sizes that are cut into blocks: every element within the exact bound,
// the epilogue of the same T, and the same bits whatever the blocks.
static void test_repair(bool small) {
  const int shapes[][3] = {{300, 410, 129}, {700, 500, 200}, {1100, 260, 64}};
  const char ops[][3] = {"NN", "TN", "NT", "TT"};
  const double ab[][2] = {{1, 0}, {-2.5, 0}, {0.3, -1.7}};
  int count = 0, by_blocks = 0, refused = 0;
  long long repaired = 0;
  std::mt19937_64 rng(1313);
  std::uniform_real_distribution<double> u(-1, 1);
  for (auto &sh : shapes)
    for (auto &op : ops) {
      if (small && (sh[0] != 300 || op[0] != op[1]))
        continue;
      const int m = sh[0], n = sh[1], k = sh[2];
      auto &sc = ab[count % 3];
      auto p = generate(Family::Rare, m, k, n, uint64_t(5000 + count), 70);
      HostMat A = store(p.a, m, k, op_is_t(op[0]), 1), B = store(p.b, k, n, op_is_t(op[1]), 3);
      HostMat C(m, n, m + 2, kCanary);
      for (int j = 0; j < n; ++j)
        for (int i = 0; i < m; ++i)
          C.set(i, j, u(rng));
      DevBuf dA(A.bits, 1), dB(B.bits, 1);
      Contract c;
      DgemmPlan plan;
      plan.contract = &c;
      DgemmDiag d;
      auto call = [&](double alpha, double beta) {
        DevBuf dC(C.bits, 1);
        const int rc = dgemm(nullptr, plan, op[0], op[1], m, n, k, alpha, dA.ptr, A.ld, dB.ptr, B.ld,
                             beta, dC.ptr, C.ld, &d);
        CUDA_OK(cudaDeviceSynchronize());
        const KernelPlan &kp = d.kernel_plan;
        if (rc || !kp.pairwise || !kp.repaired)
          fprintf(stderr, "(%d,%d,%d) %s limit %llu: rc=%d reason=%d s=%d outliers=%d pairwise=%d repaired=%lld "
                  "block %lld x %lld\n", m, n, k, op, (unsigned long long)c.workspace_limit, rc,
                  int(kp.fallback_reason), kp.basis_s, kp.outliers, kp.pairwise, (long long)kp.repaired,
                  (long long)kp.block_m, (long long)kp.block_n);
        REQUIRE(!rc && d.path == DgemmPath::Emulated && kp.pairwise && kp.repaired > 0);
        return dC.read();
      };
      const auto T = call(1, 0);
      const KernelPlan whole = d.kernel_plan;
      REQUIRE(whole.block_m == m && whole.block_n == n);
      if (!small) {
        std::vector<uint64_t> t(size_t(m) * size_t(n));
        for (int j = 0; j < n; ++j)
          std::copy_n(&T[size_t(j * C.ld)], m, &t[size_t(j) * m]);
        check_exact(p.a, p.b, m, n, k, t);
      }
      auto want = C.bits;
      const Epilogue e = make_epilogue(sc[0], sc[1]);
      for (int j = 0; j < n; ++j)
        for (int i = 0; i < m; ++i) {
          uint64_t &x = want[size_t(i + j * C.ld)];
          x = epilogue_apply_host(e, T[size_t(i + j * C.ld)], x);
        }
      for (int div : {1, 2, 3}) {
        c.workspace_limit = div == 1 ? 0 : whole.workspace_bytes / uint64_t(div);
        KernelPlan least = whole; // the smallest blocks
        least.block_m = std::min(m, 128), least.block_n = std::min(n, 128);
        blas::GemmLayout room;
        REQUIRE(plan_layout(least, {m, n, k, op_is_t(op[0]), op_is_t(op[1])}, &room));
        if (div > 1 && uint64_t(room.bytes) > c.workspace_limit) { // refused, for that reason
          DevBuf dC(C.bits, 1);
          REQUIRE(dgemm(nullptr, plan, op[0], op[1], m, n, k, sc[0], dA.ptr, A.ld, dB.ptr, B.ld, sc[1],
                        dC.ptr, C.ld, &d) == int(M1Status::PlanRejected));
          CUDA_OK(cudaDeviceSynchronize());
          REQUIRE(d.kernel_plan.fallback_reason == RejectReason::Workspace);
          compare_c(dC.read(), C.bits, "repair refused", m, n, k);
          ++refused;
          continue;
        }
        compare_c(call(sc[0], sc[1]), want, "repair", m, n, k);
        REQUIRE(d.kernel_plan.repaired == whole.repaired && d.kernel_plan.basis_s == whole.basis_s);
        by_blocks += d.kernel_plan.block_m < m || d.kernel_plan.block_n < n;
      }
      repaired += whole.repaired;
      ++count;
    }
  REQUIRE(by_blocks > 0);
  printf("PASS repairs: %d problems, %lld elements, within the exact bound; same bits in blocks (%d "
         "calls), %d refused for lack of workspace\n", count, repaired, by_blocks, refused);
}

static void test_rejections() {
  auto p = generate(Family::Uniform, 40, 64, 24, 5);
  HostMat A = store(p.a, 40, 64, false, 0), B = store(p.b, 64, 24, false, 0),
          C(40, 24, 41, kCanary);
  auto run = [&](const Contract &c, DgemmDiag &diag) {
    DevBuf dA(A.bits, 0), dB(B.bits, 0), dC(C.bits, 0);
    DgemmPlan plan;
    plan.contract = &c;
    int rc = dgemm(nullptr, plan, 'N', 'N', 40, 24, 64, 1.0, dA.ptr, A.ld,
                   dB.ptr, B.ld, 0.0, dC.ptr, C.ld, &diag);
    CUDA_OK(cudaDeviceSynchronize());
    compare_c(dC.read(), C.bits, "untouched", 40, 24, 64);
    return rc;
  };
  DgemmDiag diag;
  Contract c;
  c.workspace_limit = 1;
  REQUIRE(run(c, diag) == int(M1Status::PlanRejected) &&
          diag.kernel_plan.fallback_reason == RejectReason::Workspace);
  REQUIRE(run({Accuracy::Bounded, NAN, 0}, diag) == int(M1Status::InvalidValue));
  A.set(39, 63, -INFINITY);
  REQUIRE(run({}, diag) == int(M1Status::NonFinite) &&
          diag.kernel_plan.fallback_reason == RejectReason::NonFinite);
  printf("PASS workspace / tolerance / non-finite rejections leave C unchanged\n");
}

// Strassen with less memory: the moduli in two and in three groups, then without it. The same
// bits, whatever the split of the moduli.
static void test_strassen_groups() {
  int seen[4] = {};
  for (const auto &[m, n, k] : {std::tuple{200, 150, 170}, {129, 257, 96}, {300, 180, 250}})
    for (char ta : {'N', 'T'})
      for (auto [alpha, beta] : {std::pair{1., 0.}, {.3, -1.7}}) {
        std::mt19937_64 rng(uint64_t(m + n + ta));
        HostMat A(ta == 'N' ? m : k, ta == 'N' ? k : m, (ta == 'N' ? m : k) + 3, kQnan),
            B(k, n, k + 1, kQnan), C(m, n, m + 2, kCanary);
        fill(A, Dist::Uniform, rng), fill(B, Dist::Uniform, rng), fill(C, Dist::Uniform, rng);
        Contract c;
        PlanCache cache;
        for (int parts = 1; parts <= 4; ++parts) {
          DgemmPlan plan;
          plan.contract = &c, plan.cache = &cache, plan.strassen = 1;
          const DevBuf a(A.bits, 0), b(B.bits, 0), d(C.bits, 0);
          DgemmDiag diag;
          REQUIRE(!dgemm(nullptr, plan, ta, 'N', m, n, k, alpha, a.ptr, A.ld, b.ptr, B.ld, beta, d.ptr,
                         C.ld, &diag));
          CUDA_OK(cudaDeviceSynchronize());
          const KernelPlan &kp = diag.kernel_plan;
          REQUIRE(!c.workspace_limit || kp.workspace_bytes <= c.workspace_limit);
          REQUIRE(kp.strassen == (parts < 4) &&
                  kp.modulus_group == (parts < 4 ? (kp.basis_s + parts - 1) / parts : kp.basis_s));
          compare_c(d.read(), expected_c({M1Variant::V0, kp.basis_s, kp.qa, kp.qb}, ta, 'N', m, n, k, alpha,
                                         A, B, beta, C), "Strassen in groups", m, n, k);
          c.workspace_limit = kp.workspace_bytes - 1; // the next one has to do with less
          ++seen[parts - 1];
        }
      }
  printf("PASS Strassen with the moduli in 1, 2, 3 groups, and without: bit-identical (%d problems)\n", seen[0]);
}

// NativeCompat for every element of a product that was rounded once.
static void accurate(const test::Pair &p, int m, int n, int k, const std::vector<uint64_t> &got, int64_t ld) {
  test::ExactAcc pos, neg;
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < m; ++i) {
      const double t = std::bit_cast<double>(got[size_t(i + j * ld)]);
      pos.clear(), neg.clear();
      for (int h = 0; h < k; ++h) {
        const double x = p.a[size_t(h) * size_t(m) + size_t(i)], y = p.b[size_t(j) * size_t(k) + size_t(h)];
        (std::signbit(x) != std::signbit(y) ? neg : pos).add(x, y);
      }
      const __float128 sum = pos.value() + neg.value();
      if (!std::isfinite(t)) {
        REQUIRE(sum >= __float128(0x1.fffffffffffffp1023));
        continue;
      }
      const double mag = std::fabs(t);
      const __float128 half = mag == 0x1.fffffffffffffp1023 ? __float128(0x1p970)
                                                            : __float128(std::nextafter(mag, INFINITY) - mag) / 2;
      REQUIRE(test::ExactAcc::error(pos, neg, t) <= (sum * 0x1p-53 + half) * (1 + __float128(0x1p-100)));
    }
}
// K in panels with scales of their own (ADR-0017): every element against the exact product;
// the same bits for every storage order, epilogue and workspace limit.
static void test_scaled(bool small) {
  static const Gen gens[] = {{Family::Blocks, 60},    {Family::Uniform, 1},  {Family::Phi, 4},
                             {Family::Cancel, 1},     {Family::Zero, 1},     {Family::Rare, 70},
                             {Family::Subnormal, 1},  {Family::NearOverflow, 1}, {Family::Blocks, 1000},
                             {Family::Band, 3},       {Family::Band, 20}};
  int seen = 0, refused = 0, limited = 0, with_outliers = 0, whole = 0;
  for (const Gen &g : gens)
    for (const auto &[m, n, k, width] : {std::tuple{70, 90, 256, 128}, {150, 131, 600, 128}, {33, 257, 512, 256}}) {
      if (small && m != 70)
        continue;
      const auto p = generate(g.f, m, k, n, uint64_t(1700 + m), g.phi);
      std::vector<uint64_t> first;
      for (const char *op : {"NN", "TN", "NT", "TT"})
        for (auto [alpha, beta] : {std::pair{1., 0.}, {-2.5, 0.}, {.3, -1.7}}) {
          const HostMat A = store(p.a, m, k, op[0] == 'T', 1), B = store(p.b, k, n, op[1] == 'T', 3);
          HostMat C(m, n, m + 2, kCanary);
          std::mt19937_64 rng(9);
          fill(C, Dist::Uniform, rng);
          const DevBuf a(A.bits, 1), b(B.bits, 0);
          Contract c;
          PlanCache cache;
          DgemmPlan plan;
          plan.contract = &c, plan.cache = &cache, plan.scaled_k = width;
          for (int round = 0; round < 3; ++round) { // with less and less memory
            const DevBuf d(C.bits, 1);
            DgemmDiag diag;
            const int rc = dgemm(nullptr, plan, op[0], op[1], m, n, k, alpha, a.ptr, A.ld, b.ptr, B.ld, beta,
                                 d.ptr, C.ld, &diag);
            CUDA_OK(cudaDeviceSynchronize());
            const KernelPlan &kp = diag.kernel_plan;
            if (rc) { // not provable
              compare_c(d.read(), C.bits, "scaled panels, refused", m, n, k);
              refused += !round;
              break;
            }
            REQUIRE(!c.workspace_limit || kp.workspace_bytes <= c.workspace_limit);
            const auto got = d.read();
            if (!kp.scaled_k && round) { // not with this memory: other bits
              if (alpha == 1)
                accurate(p, m, n, k, got, C.ld);
              break;
            }
            whole += !kp.scaled_k; // another plan is right as well
            REQUIRE(!kp.scaled_k || (kp.scaled_k == width && !kp.repaired && !kp.strassen &&
                                     !plan_certify_static(kp, {m, n, k, 0, 0}, {})));
            if (first.empty()) {
              seen += kp.scaled_k > 0, with_outliers += kp.scaled_k && kp.outliers;
              accurate(p, m, n, k, got, C.ld);
              for (int j = 0; j < n; ++j)
                for (int i = 0; i < m; ++i)
                  first.push_back(got[size_t(i + j * C.ld)]);
            }
            std::vector<uint64_t> want = C.bits;
            const Epilogue e = make_epilogue(alpha, beta);
            for (int j = 0; j < n; ++j)
              for (int i = 0; i < m; ++i) {
                uint64_t &x = want[size_t(i + j * C.ld)];
                x = epilogue_apply_host(e, first[size_t(i + j * m)], x);
              }
            compare_c(got, want, "scaled panels", m, n, k);
            limited += round > 0;
            c.workspace_limit = kp.workspace_bytes - 1;
          }
        }
    }
  // Without being asked: panels of 384, and the one that the two halves of K meet in is cut
  // to 256 + 128, then to 128 + 128 + 128. One scale does not do.
  {
    const int m = 60, n = 50, k = 2560;
    const auto p = generate(Family::Blocks, m, k, n, 17, 60);
    const HostMat A = store(p.a, m, k, false, 0), B = store(p.b, k, n, true, 0), C(m, n, m, kCanary);
    const DevBuf a(A.bits, 0), b(B.bits, 0), x(C.bits, 0);
    Contract c;
    DgemmPlan plan;
    plan.contract = &c;
    DgemmDiag diag;
    REQUIRE(!dgemm(nullptr, plan, 'N', 'T', m, n, k, 1, a.ptr, A.ld, b.ptr, B.ld, 0, x.ptr, m, &diag));
    REQUIRE(diag.kernel_plan.scaled_k == 128);
    accurate(p, m, n, k, x.read(), m);
    plan.scaled_k = -1;
    REQUIRE(dgemm(nullptr, plan, 'N', 'T', m, n, k, 1, a.ptr, A.ld, b.ptr, B.ld, 0, x.ptr, m, &diag) ==
            int(M1Status::PlanRejected));
  }
  REQUIRE(seen && (small || limited)); // the small shapes are single tiles already
  printf("PASS K panels with their own scales: %d problems (%d with outliers), %d runs with less memory, %d runs in one "
         "piece after all, %d refused\n",
         seen, with_outliers, limited, whole, refused);
}

int main(int argc, char **argv) {
  test_strassen_groups();
  bool mem = argc > 1 && !std::strcmp(argv[1], "--memcheck");
  if (!mem) {
    test_stats();
    test_all_bases();
  }
  for (int rows : {128, 256, 0}) {
    sm120::tma::forced_rows = rows;
    test_product(mem);
  }
  test_sample(mem);
  test_driver(mem);
  test_split(mem);
  test_repair(mem);
  test_scaled(mem);
  test_rejections();
  printf("ALL TASK 18 GPU TESTS PASSED\n");
}
