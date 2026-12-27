// The integer kernels around the modular GEMM on their own: encoding, CRT + rounding, CRT
// with outlier products. "check": random data against the host specification, bit for bit,
// on any GPU. "time" [n]: medians; link old and new objects of the kernels to compare.
#include "../common/quiet_gpu.h"
#include "arithmetic/crt/accumulate.h"
#include "arithmetic/crt/crt_e.h"
#include "arithmetic/quantize/quantize.h"
#include "arithmetic/rns/residue.h"
#include "dispatcher/features/stats.h"
#include "kernels/sm120/crt_v0/crt_pack.h"
#include "kernels/sm120/encode/encode.h"
#include "kernels/sm120/outlier/outlier_pack.h"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <functional>
#include <random>
using namespace residuum;
using namespace residuum::arith;
constexpr int T = dispatch::kOutliers;
#define OK(x)                                                                  \
  do {                                                                         \
    if (int e_ = int(x)) {                                                     \
      fprintf(stderr, "%s:%d rc=%d %s\n", __FILE__, __LINE__, e_, #x);         \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)
template <class X> struct Dev {
  X *p;
  size_t n;
  explicit Dev(size_t n) : n(n) { OK(cudaMalloc(&p, n * sizeof(X))); }
  explicit Dev(const std::vector<X> &h) : Dev(h.size()) {
    OK(cudaMemcpy(p, h.data(), n * sizeof(X), cudaMemcpyHostToDevice));
  }
  std::vector<X> read() const {
    std::vector<X> h(n);
    OK(cudaMemcpy(h.data(), p, n * sizeof(X), cudaMemcpyDeviceToHost));
    return h;
  }
  ~Dev() { cudaFree(p); }
};
struct Data { // op(A) = A (m x k, column-major), B_row[j + h * n] = op(B)
  int m, n, k, s, q;
  std::vector<double> A, B;
  std::vector<int32_t> a, b, ia, ib;
  std::vector<uint64_t> va, vb;
  std::vector<uint8_t> R;
  Data(int m, int n, int k, int s, int q, int seed) : m(m), n(n), k(k), s(s), q(q) {
    std::mt19937_64 rng{uint64_t(seed)};
    auto real = [&] {
      const uint64_t bits = (rng() & 0x800fffffffffffffull) | uint64_t(1023 - 40 + int(rng() % 41)) << 52;
      return rng() % 64 ? std::bit_cast<double>(bits) : 0.;
    };
    A.resize(size_t(m) * size_t(k)), B.resize(size_t(n) * size_t(k));
    for (auto *x : {&A, &B})
      for (double &v : *x)
        v = real();
    // The largest elements but four fix the scale, as in the outlier split.
    auto side = [&](std::vector<double> &x, int count, std::vector<int32_t> &e,
                    std::vector<int32_t> &index, std::vector<uint64_t> &value) {
      index.assign(size_t(count) * T, -1), value.assign(size_t(count) * T, 0);
      for (int v = 0; v < count; ++v) {
        const int top = -int(rng() % 8);
        e.push_back(top + 1 - q);
        for (int o = 0; o < T; ++o)
          if (rng() % 8 && k >= T) {
            const int h = int(int64_t(k) * o / T + int64_t(rng() % uint64_t(k / T)));
            double &y = x[size_t(v) + size_t(h) * size_t(count)];
            y = std::ldexp(1 + double(rng() >> 12) * 0x1p-52, top + 1 + int(rng() % 30)) * (rng() % 2 ? 1 : -1);
            index[size_t(v * T + o)] = h, value[size_t(v * T + o)] = std::bit_cast<uint64_t>(y);
          }
      }
    };
    side(A, m, a, ia, va);
    side(B, n, b, ib, vb);
    const auto &t = *find_basis(s);
    R.resize(size_t(s) * size_t(m) * size_t(n));
    for (int l = 0; l < s; ++l)
      for (size_t i = 0; i < size_t(m) * size_t(n); ++i)
        R[size_t(l) * size_t(m) * size_t(n) + i] = uint8_t(rng() % t.moduli[l]);
  }
};
static uint64_t bits_of(double x) { return std::bit_cast<uint64_t>(x); }

static void check(const Data &d) {
  const auto &t = *find_basis(d.s);
  const Dev<double> A(d.A), B(d.B);
  const Dev<int32_t> a(d.a), b(d.b), ia(d.ia), ib(d.ib);
  const Dev<uint64_t> va(d.va), vb(d.vb);
  const Dev<uint8_t> R(d.R);
  const size_t mk = size_t(d.m) * size_t(d.k), mn = size_t(d.m) * size_t(d.n);
  std::vector<double> turned(mk + size_t(d.m)); // vectors as columns, ld = k + 1
  for (int i = 0; i < d.m; ++i)
    for (int h = 0; h < d.k; ++h)
      turned[size_t(i) * size_t(d.k + 1) + size_t(h)] = d.A[size_t(i) + size_t(h) * size_t(d.m)];
  const Dev<double> At(turned);
  for (int cut : {0, d.q}) {
    const int bits = cut ? d.q : 127; // the outliers are far above 2^q
    // 16 bytes behind the planes must stay as they are; +1: planes that are not aligned.
    const std::vector<int8_t> blank(size_t(d.s) * mk + 16, 99);
    const Dev<int8_t> P(blank), Q(blank), V(blank), W(blank);
    OK(sm120::encode_matrix(nullptr, 1, t, d.k, d.m, At.p, d.k + 1, a.p, V.p, cut, bits));
    OK(sm120::encode_matrix(nullptr, 1, t, d.k, d.m, At.p, d.k + 1, a.p, W.p + 1, cut, bits));
    OK(sm120::encode_matrix_a_rowmajor(nullptr, t, d.m, d.k, A.p, d.m, a.p, P.p, cut, bits));
    OK(sm120::encode_matrix(nullptr, 0, t, d.m, d.k, A.p, d.m, a.p, Q.p, cut));
    const auto p = P.read(), q = Q.read(), v = V.read(), w = W.read();
    OK(p != v || !std::equal(p.begin(), p.end() - 16, w.begin() + 1) || w[0] != 99);
    OK(!std::all_of(p.end() - 16, p.end(), [](int8_t x) { return x == 99; }));
    for (int i = 0; i < d.m; ++i)
      for (int h = 0; h < d.k; ++h) {
        uint64_t x = bits_of(d.A[size_t(i) + size_t(h) * size_t(d.m)]);
        if (cut && (x << 1) && top_exponent(x) >= d.a[size_t(i)] + cut)
          x = 0;
        uint32_t limb[4];
        const bool neg = quantize_one(x, d.a[size_t(i)], limb, 4);
        for (int l = 0; l < d.s; ++l) {
          const int8_t want = residue_centered(limb, 4, neg, t.moduli[l]);
          OK(p[(size_t(l) * size_t(d.m) + size_t(i)) * size_t(d.k) + size_t(h)] != want);
          OK(q[(size_t(l) * size_t(d.k) + size_t(h)) * size_t(d.m) + size_t(i)] != want);
        }
      }
  }
  std::vector<double> old(mn, 1.25);
  for (auto [alpha, beta] : {std::pair{1., 0.}, {-2.5, 0.}, {.3, -1.7}}) {
    const Epilogue epi = make_epilogue(alpha, beta);
    const Dev<double> C(old), D(old);
    OK(sm120::crt_pack(nullptr, t, d.m, d.n, R.p, a.p, b.p, C.p, d.m, epi));
    const bool split = t.crt_e_limbs >= 4;
    if (split)
      OK(sm120::outlier_pack(nullptr, t, d.m, d.n, R.p, a.p, b.p, d.q, T, {ia.p, va.p},
                             {ib.p, vb.p}, A.p, d.m, B.p, d.n, D.p, d.m, epi));
    const auto c = C.read(), e = D.read();
    for (int j = 0; j < d.n; ++j)
      for (int i = 0; i < d.m; ++i) {
        const size_t at = size_t(i) + size_t(j) * size_t(d.m);
        uint32_t r[basis::kMaxModuli], z[8]{};
        for (int l = 0; l < d.s; ++l)
          r[l] = d.R[size_t(l) * mn + at];
        const bool neg = crt_e(t, r, z);
        const int unit = d.a[size_t(i)] + d.b[size_t(j)];
        OK(bits_of(c[at]) != epilogue_apply_host(epi, pack_rne(z, 8, neg, unit), bits_of(1.25)));
        if (!split)
          continue;
        uint64_t dense[4];
        for (int w = 0; w < 4; ++w)
          dense[w] = z[2 * w] | uint64_t(z[2 * w + 1]) << 32;
        Acc256 acc{};
        acc_add(acc, dense, neg);
        for (int o = 0; o < T; ++o) {
          const int ka = d.ia[size_t(i * T + o)], kb = d.ib[size_t(j * T + o)];
          if (ka >= 0)
            acc_add_product(acc, d.va[size_t(i * T + o)],
                            bits_of(d.B[size_t(j) + size_t(ka) * size_t(d.n)]), unit);
          if (kb >= 0) {
            const uint64_t x = bits_of(d.A[size_t(i) + size_t(kb) * size_t(d.m)]);
            if ((x << 1) && top_exponent(x) < d.a[size_t(i)] + d.q)
              acc_add_product(acc, x, d.vb[size_t(j * T + o)], unit);
          }
        }
        const bool minus = acc.w[3] >> 63;
        Acc256 mag{};
        acc_add(mag, acc.w, minus);
        uint32_t limb[8];
        for (int w = 0; w < 4; ++w)
          limb[2 * w] = uint32_t(mag.w[w]), limb[2 * w + 1] = uint32_t(mag.w[w] >> 32);
        OK(bits_of(e[at]) != epilogue_apply_host(epi, pack_rne(limb, 8, minus, unit), bits_of(1.25)));
      }
  }
}

int main(int argc, char **argv) {
  if (argc < 2 || !std::strcmp(argv[1], "check")) {
    int count = 0;
    for (int s : {2, 8, 12, 16, 17, 20, 21, 24})
      for (int q : {30, 56, 64, 71, 85}) {
        for (int k : {90, 16, 144, 208}) // not a multiple of 16; one group; whole and cut tiles
          check(Data(131 + count, 77, k, s, q, count));
        ++count;
      }
    printf("PASS encode, CRT, outlier CRT == host specification (%d cases)\n", 4 * count);
    return 0;
  }
  const int n = argc > 2 ? atoi(argv[2]) : 4096;
  cudaEvent_t e0, e1;
  OK(cudaEventCreate(&e0));
  OK(cudaEventCreate(&e1));
  auto time = [&](const std::function<int()> &f) {
    auto ms = on_quiet_gpu([&] {
      std::vector<float> v;
      for (int i = -2; i < 20; ++i) {
        float t;
        OK(cudaEventRecord(e0));
        OK(f());
        OK(cudaEventRecord(e1));
        OK(cudaEventSynchronize(e1));
        OK(cudaEventElapsedTime(&t, e0, e1));
        if (i >= 0)
          v.push_back(t);
      }
      return v;
    });
    std::sort(ms.begin(), ms.end());
    return double(ms[ms.size() / 2]);
  };
  printf("%3s %3s | %9s %9s | %7s %7s ms, %d^2\n", "s", "q", "encode", "enc. op", "crt", "outlier", n);
  for (auto [s, q] : {std::pair{16, 56}, {17, 60}, {20, 71}, {21, 75}, {24, 86}}) {
    const Data d(n, n, n, s, q, s);
    const auto &t = *find_basis(s);
    const Dev<double> A(d.A), B(d.B), C(d.A.size());
    const Dev<int32_t> a(d.a), b(d.b), ia(d.ia), ib(d.ib);
    const Dev<uint64_t> va(d.va), vb(d.vb);
    const Dev<uint8_t> R(d.R);
    auto *P = reinterpret_cast<int8_t *>(R.p);
    const double crt = time([&] { return sm120::crt_pack(nullptr, t, n, n, R.p, a.p, b.p, C.p, n); });
    const double out = time([&] {
      return sm120::outlier_pack(nullptr, t, n, n, R.p, a.p, b.p, q, T, {ia.p, va.p}, {ib.p, vb.p},
                                 A.p, n, B.p, n, C.p, n, {});
    });
    const double direct = time([&] { return sm120::encode_matrix(nullptr, 1, t, n, n, B.p, n, b.p, P, 0, q); });
    const double turned = time([&] {
      return sm120::encode_matrix_a_rowmajor(nullptr, t, n, n, A.p, n, a.p, P, 0, q);
    });
    printf("%3d %3d | %9.3f %9.3f | %7.3f %7.3f\n", s, q, direct, turned, crt, out);
    fflush(stdout);
  }
}
