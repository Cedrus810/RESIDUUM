#include "arithmetic/reference/gemm_ref.h"
#include "common/check.h"
#include "common/generators.h"
#include "mpfr_oracle/exact_gemm.h"
#include <cmath>
using namespace residuum::arith;
using namespace residuum::oracle;
using namespace residuum::test;
using std::vector;
const auto &t = *find_basis(16);
template <int N> mpz_class value(const Integer<N> &x) {
  return integer(x.limb, N, x.neg);
}
void matrices() {
  std::ifstream f("gemm_cases/matrices.txt");
  std::string name;
  int m, k, n, count = 0;
  while (f >> name >> m >> k >> n) {
    vector<double> a(m * k), b(k * n);
    for (auto data : {&a, &b})
      for (auto &x : *data) {
        uint64_t v;
        CHECK(f >> std::hex >> v);
        x = std::bit_cast<double>(v);
      }
    f >> std::dec;
    vector<uint64_t> c(m * n), g(m * n), h(m * n);
    RefDebug d;
    CHECK(gemm_ref(t, m, n, k, a.data(), m, b.data(), k, c.data(), m, &d) ==
          RefStatus::Ok);
    exact_gemm(m, n, k, a.data(), m, b.data(), k, g.data(), m);
    mpfr_gemm(m, n, k, a.data(), m, b.data(), k, h.data(), m);
    CHECK(g == h);
    auto match = [&](const auto &data) {
      for (auto x : data) {
        mpz_class z;
        CHECK(f >> z && z == x);
      }
    };
    auto planes = [&](const auto &input, const auto &encoded) {
      for (int l = 0; l < t.s; ++l)
        for (size_t idx = 0; idx < input.size(); ++idx) {
          int p = t.moduli[l];
          auto x = value(input[idx]);
          int r = int(mpz_fdiv_ui(x.get_mpz_t(), p));
          CHECK(encoded[l * input.size() + idx] == (r > p / 2 ? r - p : r));
        }
    };
    planes(d.X, d.xr);
    planes(d.Y, d.yr);
    match(d.a);
    match(d.b);
    match(d.exact_a);
    match(d.exact_b);
    auto integers = [&](const auto &data) {
      for (auto &x : data) {
        mpz_class z;
        CHECK(f >> z && z == value(x));
      }
    };
    integers(d.X);
    integers(d.Y);
    integers(d.Z);
    match(c);
    match(d.residues);
    match(g);
    for (int i = 0; i < m; ++i)
      for (int j = 0; j < n; ++j) {
        int index = j * m + i;
        mpz_class z = 0;
        mpq_class sa = 0, sb = 0, truth = 0;
        for (int l = 0; l < k; ++l) {
          z += value(d.X[l * m + i]) * value(d.Y[j * k + l]);
          mpq_class x(a[l * m + i]), y(b[j * k + l]);
          sa += abs(x);
          sb += abs(y);
          truth += x * y;
        }
        CHECK(value(d.Z[index]) == z);
        int e = d.a[i] + d.b[j];
        CHECK(rounded(z, e) == c[index]);
        mpq_class ea = scaled(!d.exact_a[i], d.a[i] - 1),
                  eb = scaled(!d.exact_b[j], d.b[j] - 1);
        mpq_class bound = ea * sb + eb * sa + k * ea * eb;
        CHECK(abs(scaled(z, e) - truth) <= bound);
        double out = std::bit_cast<double>(c[index]);
        if (std::isfinite(out)) {
          int exp = int((c[index] >> 52) & 2047);
          CHECK(abs(mpq_class(out) - truth) <=
                bound + scaled(1, std::max(exp, 1) - 1076));
        }
        if (name == "exact")
          CHECK(d.exact_a[i] && d.exact_b[j] && c[index] == g[index]);
        if (name == "uniform") {
          auto key = [](uint64_t b) {
            constexpr uint64_t sign = 1ull << 63;
            return (b & sign) ? sign - (b & (sign - 1)) : sign + b;
          };
          uint64_t ka = key(c[index]), kb = key(g[index]);
          CHECK((ka >= kb ? ka - kb : kb - ka) <= 1);
        }
      }
    ++count;
  }
  CHECK(count == 16);
}
void edges() {
  double a[] = {1023, NAN, 1, NAN}, b[] = {1023, 1, NAN};
  uint64_t c[] = {42, 43};
  auto &small = *find_basis(2);
  CHECK(gemm_with_budget({20, 20, true}, small, 1, 1, 2, a, 2, b, 3, c, 2) ==
            RefStatus::PlanRejected &&
        c[0] == 42);
  CHECK(gemm_ref(small, 1, 1, 2, a, 2, b, 3, c, 2) == RefStatus::Ok);
  CHECK(gemm_ref(t, 1, 1, 2, a, 2, b, 3, c, 2) == RefStatus::Ok &&
        std::bit_cast<double>(c[0]) == 1023. * 1023 + 1 && c[1] == 43);
  for (double x : {NAN, INFINITY, -INFINITY}) {
    b[1] = x;
    c[0] = 42;
    CHECK(gemm_ref(t, 1, 1, 2, a, 2, b, 3, c, 2) == RefStatus::NonFinite &&
          c[0] == 42 && c[1] == 43);
  }
  for (int k : {133119, 133120, 133121, 140000}) {
    vector<double> x(k, 127), y(2 * k, 127);
    std::fill(y.begin() + k, y.end(), -127);
    RefDebug d;
    CHECK(gemm_ref(t, 1, 2, k, x.data(), 1, y.data(), k, c, 1, &d) ==
          RefStatus::Ok);
    CHECK(d.certificate.chunk[0] == 133120);
    for (int j = 0; j < 2; ++j) {
      int64_t want = int64_t(127) * 127 * k * (j ? -1 : 1);
      CHECK(value(d.Z[j]) == want && std::bit_cast<double>(c[j]) == want);
    }
    if (k == 140000) {
      uint64_t g[2];
      exact_gemm(1, 2, k, x.data(), 1, y.data(), k, g, 1);
      CHECK(g[0] == c[0] && g[1] == c[1]);
    }
  }
  for (int i = 0; i <= int(Family::NearOverflow); ++i) {
    auto d = generate(Family(i), 3, 8, 4, 181);
    uint64_t g[12], h[12], r[12];
    exact_gemm(3, 4, 8, d.a.data(), 3, d.b.data(), 8, g, 3);
    mpfr_gemm(3, 4, 8, d.a.data(), 3, d.b.data(), 8, h, 3);
    CHECK(std::equal(g, g + 12, h));
    CHECK(gemm_ref(t, 3, 4, 8, d.a.data(), 3, d.b.data(), 8, r, 3) ==
          RefStatus::Ok);
    if (Family(i) == Family::Tie)
      CHECK(std::equal(g, g + 12, r));
  }
}
int main() {
  std::ifstream f("gemm_cases/budget.txt");
  int k, a, b, count = 0;
  while (f >> k >> a >> b) {
    auto q = plan_bits(t, k);
    CHECK(q.ok && q.qa == a && q.qb == b);
    ++count;
  }
  CHECK(count == 5);
  residuum::basis::Table tiny{};
  tiny.P[0] = 15;
  CHECK(!plan_bits(tiny, 16).ok);
  uint32_t u[4] = {0, 0, 0, 0x80000000};
  CHECK(!certify(*find_basis(24), INT64_MAX, u, u, 4, 32).unique_crt);
  matrices();
  edges();
}
