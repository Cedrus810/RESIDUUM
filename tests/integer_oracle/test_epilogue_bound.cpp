// B-book Task 17: extended certified bound with the alpha/beta epilogue,
//   |D - (alpha AB + beta C)| <= |alpha| (bound + 1/2 ulp(T))
//                                + 1/2 ulp(fl(beta C)) + 1/2 ulp(D),
// checked element-wise with GMP rationals, where bound is the L10
// quantization bound and D follows arithmetic/rounding/epilogue.h exactly as
// the device does (the GPU tests prove device D == this host D bit for bit).
#include "arithmetic/reference/gemm_ref.h"
#include "arithmetic/rounding/epilogue.h"
#include "common/check.h"
#include "common/generators.h"
#include <cmath>
using namespace residuum::arith;
using namespace residuum::test;
using std::vector;

static mpq_class half_ulp(uint64_t bits) {
  int e = int((bits >> 52) & 2047);
  return scaled(1, std::max(e, 1) - 1076);
}

// Optional arguments "i n": only every n-th generator config, starting at i.
int main(int argc, char **argv) {
  const int part = argc > 2 ? std::atoi(argv[1]) : 0;
  const int parts = argc > 2 ? std::atoi(argv[2]) : 1;
  CHECK(parts > 0 && part >= 0 && part < parts);
  const auto &t = *find_basis(16);
  const int shapes[][3] = {{1, 2, 1}, {7, 12, 5}, {33, 64, 17}, {128, 128, 128}};
  const double ab[][2] = {{1.0, 0.0}, {-2.5, 0.0}, {1.0, 1.0}, {0.3, -1.7}};
  const Family families[] = {
      Family::Uniform, Family::Hpl,     Family::Phi,      Family::Phi,
      Family::Scaled,  Family::Cancel,  Family::Sparse,   Family::Normal,
      Family::RankDef, Family::Tie,     Family::Zero,     Family::MinNormal,
      Family::Subnormal, Family::NearOverflow};
  std::mt19937_64 rng(1717);
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  long checked = 0, skipped_nonfinite = 0;
  int fi = 0;
  for (Family f : families) {
    double phi = (f == Family::Phi && fi == 3) ? 4.0 : 1.0;
    if (fi++ % parts != part)
      continue;
    for (auto &sh : shapes) {
      int m = sh[0], k = sh[1], n = sh[2];
      Pair p = generate(f, m, k, n, 1700 + fi * 7 + m, phi);
      vector<uint64_t> T(size_t(m) * n);
      RefDebug d;
      CHECK(gemm_ref(t, m, n, k, p.a.data(), m, p.b.data(), k, T.data(), m,
                     &d) == RefStatus::Ok);
      // Exact row/column 1-norms and AB, once per matrix.
      vector<mpq_class> sa(m), sb(n), truth(size_t(m) * n);
      for (int i = 0; i < m; ++i)
        for (int h = 0; h < k; ++h)
          sa[i] += abs(mpq_class(p.a[size_t(h) * m + i]));
      for (int j = 0; j < n; ++j)
        for (int h = 0; h < k; ++h)
          sb[j] += abs(mpq_class(p.b[size_t(j) * k + h]));
      for (int j = 0; j < n; ++j)
        for (int i = 0; i < m; ++i) {
          mpq_class s = 0;
          for (int h = 0; h < k; ++h)
            s += mpq_class(p.a[size_t(h) * m + i]) *
                 mpq_class(p.b[size_t(j) * k + h]);
          truth[size_t(j) * m + i] = s;
        }
      vector<double> C0(size_t(m) * n);
      for (auto &c : C0)
        c = u(rng);
      for (auto &pr : ab) {
        Epilogue e = make_epilogue(pr[0], pr[1]);
        mpq_class alpha(pr[0]), beta(pr[1]);
        for (int j = 0; j < n; ++j)
          for (int i = 0; i < m; ++i) {
            size_t idx = size_t(j) * m + i;
            uint64_t tb = T[idx];
            uint64_t cb = std::bit_cast<uint64_t>(C0[idx]);
            uint64_t db = epilogue_apply_host(e, tb, cb);
            double D = std::bit_cast<double>(db);
            double bc = pr[1] * C0[idx];
            if (!std::isfinite(D) || !std::isfinite(std::bit_cast<double>(tb)) ||
                !std::isfinite(bc)) {
              ++skipped_nonfinite;
              continue;
            }
            mpq_class ea = scaled(!d.exact_a[i], d.a[i] - 1),
                      eb = scaled(!d.exact_b[j], d.b[j] - 1);
            mpq_class bound = ea * sb[j] + eb * sa[i] + k * ea * eb;
            mpq_class rhs = abs(alpha) * (bound + half_ulp(tb)) +
                            (pr[1] != 0.0
                                 ? half_ulp(std::bit_cast<uint64_t>(bc))
                                 : mpq_class(0)) +
                            half_ulp(db);
            mpq_class lhs = abs(mpq_class(D) - (alpha * truth[idx] +
                                                beta * mpq_class(C0[idx])));
            CHECK(lhs <= rhs);
            ++checked;
          }
      }
    }
  }
  std::cout << "PASS epilogue bound: " << checked
            << " elements checked (part " << part << " of " << parts
            << " of 14 generator configs x 4 shapes x 4 (alpha,beta)), "
            << skipped_nonfinite << " non-finite outputs skipped\n";
  return 0;
}
