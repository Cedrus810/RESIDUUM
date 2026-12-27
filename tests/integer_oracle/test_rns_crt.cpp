#include "arithmetic/crt/crt_e.h"
#include "arithmetic/crt/crt_g.h"
#include "arithmetic/rns/moduli.h"
#include "arithmetic/rns/residue.h"
#include "common/check.h"
using namespace residuum::arith;
// The residues of the packed encoders against the plain ones: every modulus of every basis.
template <int kDigits> static long shifted(std::mt19937 &rng) {
  long count = 0;
  for (int s = 2; s <= 24; ++s) {
    const Moduli plain = make_moduli(*find_basis(s));
    ShiftedModuli mod;
    CHECK(make_shifted_moduli(*find_basis(s), &mod));
    for (int it = 0; it < 4000; ++it) {
      uint32_t x[4]{};
      for (int i = 0; i < kDigits; ++i) { // all ones, zeros, one bit, anything
        const uint32_t kind = it < 2 ? uint32_t(it) : rng() % 4;
        const uint32_t v = kind == 0 ? 0xffff : kind == 1 ? 0 : kind == 2 ? 1u << rng() % 16 : rng() & 0xffff;
        x[i / 2] |= v << (16 * (i % 2));
      }
      for (bool neg : {false, true}) {
        int32_t d[kDigits];
        signed_digits(x, neg, d);
        uint32_t word = 0, center = 0;
        for (int l = 0; l < s; ++l) {
          const uint32_t r = shifted_residue(d, mod, l);
          CHECK(r < mod.p[l]);
          CHECK(int(r) - int(mod.center[l]) == centered_residue(x, neg, plain, l));
          word |= r << (8 * (l % 4)), center |= mod.center[l] << (8 * (l % 4));
          if (l % 4 == 3) {
            const uint32_t w = sub_bytes(word, center);
            for (int j = 0; j < 4; ++j)
              CHECK(int8_t(w >> (8 * j)) == centered_residue(x, neg, plain, l - 3 + j));
            word = center = 0;
          }
          ++count;
        }
      }
    }
  }
  return count;
}
int main() {
  {
    std::mt19937 rng(16);
    const long n = shifted<4>(rng) + shifted<5>(rng) + shifted<6>(rng) + shifted<8>(rng);
    std::cout << "PASS packed residues == residues, " << n << " values, all bases\n";
  }
  CHECK(!find_basis(1) && !find_basis(25));
  std::ifstream tables("basis.txt");
  std::mt19937 rng(181);
  for (int s = 2; s <= 24; ++s) {
    auto &t = *find_basis(s);
    int size, n;
    mpz_class p;
    CHECK(tables >> size >> n >> p);
    CHECK(t.s == size && s == size && t.crt_e_limbs == n &&
          p == integer(t.P, 7));
    for (auto field : {t.moduli, t.safe_k})
      for (int i = 0; i < s; ++i) {
        unsigned v;
        CHECK(tables >> v && v == field[i]);
      }
    for (int i = 0; i < s; ++i)
      CHECK(tables >> p && p == integer(t.weights[i], 7));
    int m = t.moduli[s - 1];
    auto check = [&](int a) {
      CHECK(reduce_acc(a, m) == unsigned((a % m + m) % m));
    };
    for (int l = s == 2 ? 0 : s - 1; l < s; ++l) {
      m = t.moduli[l];
      for (int a :
           {INT32_MIN, INT32_MIN + 1, -m, -1, 0, 1, m - 1, m, INT32_MAX})
        check(a);
      for (int i = 0; i < 1000000; ++i)
        check(int32_t(rng()));
    }
  }
  std::ifstream rf("residue.txt");
  mpz_class z;
  int count = 0;
  while (rf >> z) {
    uint32_t x[4]{};
    CHECK(mpz_sizeinbase(z.get_mpz_t(), 2) <= 128);
    mpz_export(x, nullptr, -1, 4, 0, 0, z.get_mpz_t());
    for (int i = 0; i < 16; ++i) {
      int p = find_basis(16)->moduli[i], r;
      CHECK(rf >> r && abs(r) <= p / 2 &&
            residue_centered(x, 4, z < 0, p) == r);
    }
    ++count;
  }
  CHECK(count == 256);
  std::ifstream cf("crt_s16.txt");
  int s, counts[25]{};
  while (cf >> s >> z) {
    auto &t = *find_basis(s);
    int n = t.crt_e_limbs;
    uint32_t r[24], x[7]{}, y[7]{};
    mpz_class p = integer(t.P, n), sum = 0;
    for (int l = 0; l < s; ++l) {
      CHECK(cf >> r[l]);
      sum += r[l] * integer(t.weights[l], n);
    }
    mpz_class v = sum % p;
    if (2 * v > p)
      v -= p;
    CHECK(z == v);
    bool a = crt_e(t, r, x), b = crt_g(t, r, y);
    CHECK(a == b && integer(x, n, a) == z && integer(y, n, b) == z);
    int fault = counts[s]++ % s;
    r[fault] = (r[fault] + 1) % t.moduli[fault];
    a = crt_e(t, r, x);
    CHECK(integer(x, n, a) != z);
  }
  for (int size : {2, 5, 12, 16, 20, 24})
    CHECK(counts[size] >= 3000);
  // center() == mod_center() for S from random residues, for all-maximal
  // residues, and for integers next to 0, P/2 and P, where the quotient or the
  // sign is about to change.
  auto centers = [&rng]<int N>(const residuum::basis::Table &t) {
    const CrtQuotient c = crt_quotient(t);
    const mpz_class P = integer(t.P, N);
    CHECK(int(mpz_sizeinbase(P.get_mpz_t(), 2)) == t.p_bits);
    auto same = [&](const uint32_t *r) {
      WideUint<N> a{}, b;
      uint32_t bound = 0;
      for (int l = 0; l < t.s; ++l) {
        mul_add_small(a, t.weights[l], r[l]);
        bound += t.moduli[l] - 1;
      }
      b = a;
      CHECK(mod_center(a, t.P, bound) == center(b, t.P, c));
      CHECK(!compare(a.limb, b.limb, N));
    };
    uint32_t r[24];
    for (int i = 0; i < 100000; ++i) {
      for (int l = 0; l < t.s; ++l)
        r[l] = i ? rng() % t.moduli[l] : t.moduli[l] - 1;
      same(r);
    }
    for (const mpz_class &base : {mpz_class(0), mpz_class(P / 2)})
      for (int d = -2000; d <= 2000; ++d) {
        for (int l = 0; l < t.s; ++l)
          r[l] = uint32_t(mpz_fdiv_ui(mpz_class(base + d).get_mpz_t(), t.moduli[l]));
        same(r);
      }
  };
  for (int size = 2; size <= 24; ++size) {
    auto &t = *find_basis(size);
    [&]<size_t... I>(std::index_sequence<I...>) {
      ((t.crt_e_limbs == I + 1 ? centers.template operator()<I + 1>(t) : void()),
       ...);
    }(std::make_index_sequence<7>{});
  }
  auto worst = []<int N>(const residuum::basis::Table &t) {
    WideUint<N> acc{};
    mpz_class sum = 0;
    for (int l = 0; l < t.s; ++l) {
      mul_add_small(acc, t.weights[l], t.moduli[l] - 1);
      sum += integer(t.weights[l], N) * (t.moduli[l] - 1);
      CHECK(integer(acc.limb, N) == sum);
    }
  };
  for (int size = 2; size <= 24; ++size) {
    auto &t = *find_basis(size);
    [&]<size_t... I>(std::index_sequence<I...>) {
      ((t.crt_e_limbs == I + 1 ? worst.template operator()<I + 1>(t) : void()),
       ...);
    }(std::make_index_sequence<7>{});
  }
}
