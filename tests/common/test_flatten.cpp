// interpose/cutensor/flatten.h: random contractions, summed index by index and as the product
// that flatten finds. Integers, so both are exact.
#include "interpose/cutensor/flatten.h"
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <string>
using namespace residuum::interpose;
#define CHECK(x)                                                                                   \
  do {                                                                                             \
    if (!(x)) {                                                                                    \
      std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #x);                                      \
      std::exit(1);                                                                                \
    }                                                                                              \
  } while (0)
static size_t span(const Tensor &t) {
  int64_t last = 0;
  for (size_t i = 0; i < t.len.size(); ++i)
    last += (t.len[i] - 1) * t.stride[i];
  return size_t(last + 1);
}
static void compare(const Tensor (&t)[3], const Product &p, std::mt19937 &rng) {
  std::vector<long> x[3];
  for (int i = 0; i < 3; ++i) {
    x[i].resize(span(t[i]));
    for (long &v : x[i])
      v = long(rng() % 19) - 9;
  }
  std::vector<long> want = x[2], got = x[2];
  std::vector<int32_t> ids;
  std::vector<int64_t> len;
  for (const Tensor &s : t)
    for (size_t i = 0; i < s.mode.size(); ++i)
      if (std::find(ids.begin(), ids.end(), s.mode[i]) == ids.end())
        ids.push_back(s.mode[i]), len.push_back(s.len[i]);
  std::vector<int64_t> at(ids.size(), 0);
  std::vector<char> touched(want.size(), 0);
  for (bool more = true; more;) {
    int64_t o[3] = {};
    for (int s = 0; s < 3; ++s)
      for (size_t i = 0; i < t[s].mode.size(); ++i)
        o[s] += t[s].stride[i] * at[size_t(std::find(ids.begin(), ids.end(), t[s].mode[i]) - ids.begin())];
    if (!touched[size_t(o[2])])
      touched[size_t(o[2])] = 1, want[size_t(o[2])] = 0;
    want[size_t(o[2])] += x[0][size_t(o[0])] * x[1][size_t(o[1])];
    more = false;
    for (size_t i = 0; i < at.size() && !more; ++i)
      more = ++at[i] < len[i] ? true : (at[i] = 0, false);
  }
  const auto &A = x[p.swapped], &B = x[!p.swapped];
  for (int64_t b = 0; b < p.batch; ++b)
    for (int64_t j = 0; j < p.n; ++j)
      for (int64_t i = 0; i < p.m; ++i) {
        long s = 0;
        for (int64_t h = 0; h < p.k; ++h)
          s += A.at(size_t(b * p.sa + (p.ta ? h + i * p.lda : i + h * p.lda))) *
               B.at(size_t(b * p.sb + (p.tb ? j + h * p.ldb : h + j * p.ldb)));
        got.at(size_t(b * p.sc + i + j * p.ldc)) = s;
      }
  CHECK(got == want);
}
// "Lij,jk->ikL" with row-major tensors, as NumPy has them.
static bool numpy(const std::string &s, const std::vector<int64_t> &len, const std::string &names, Tensor (&t)[3]) {
  const size_t comma = s.find(','), arrow = s.find("->");
  const std::string part[] = {s.substr(0, comma), s.substr(comma + 1, arrow - comma - 1), s.substr(arrow + 2)};
  for (int i = 0; i < 3; ++i) {
    t[i] = {};
    int64_t stride = 1;
    for (size_t j = part[i].size(); j--;) {
      const int64_t l = len[names.find(part[i][j])];
      t[i].mode.push_back(part[i][j]), t[i].len.push_back(l), t[i].stride.push_back(stride);
      stride *= l;
    }
  }
  return true;
}
int main() {
  std::mt19937 rng(7);
  Tensor t[3];
  Product p;
  // gpu4pyscf's exchange matrix and MP2 integrals.
  numpy("nikL,njkL->nij", {1, 5, 6, 3, 4}, "nijkL", t);
  CHECK(flatten(t[0], t[1], t[2], &p) && p.batch == 1 && p.k == 12 && p.ldc == 6);
  compare(t, p, rng);
  numpy("Lij,jk->ikL", {4, 5, 6, 3}, "Lijk", t);
  CHECK(flatten(t[0], t[1], t[2], &p) && p.batch == 5 && p.m * p.n == 12 && p.k == 6);
  compare(t, p, rng);
  numpy("uvP,ui->ivP", {5, 6, 7, 3}, "uvPi", t);
  CHECK(flatten(t[0], t[1], t[2], &p) && p.batch == 1 && p.m * p.n == 3 * 42 && p.k == 5);
  compare(t, p, rng);
  numpy("ij,ij->i", {5, 6}, "ij", t); // no free index
  CHECK(!flatten(t[0], t[1], t[2], &p));
  numpy("ij,j->i", {5, 6}, "ij", t); // a vector
  CHECK(!flatten(t[0], t[1], t[2], &p));
  int found = 0, batches = 0, padded = 0;
  for (int c = 0; c < 60000; ++c) {
    std::vector<int32_t> in[3];
    std::vector<int64_t> len;
    const int groups = 2 + int(rng() % 4);
    for (int g = 0; g < groups; ++g) {
      static const int where[] = {3, 5, 6, 7, 3, 5, 6, 1}; // bits: A, B, C
      const int w = g < 3 ? where[g] : where[rng() % 8];
      len.push_back(rng() % 12 ? 2 + rng() % 3 : 1);
      for (int s = 0; s < 3; ++s)
        if (w >> s & 1)
          in[s].push_back(g);
    }
    bool gaps = false;
    for (int s = 0; s < 3; ++s) {
      std::shuffle(in[s].begin(), in[s].end(), rng);
      t[s] = {};
      int64_t stride = 1;
      for (int32_t id : in[s]) {
        t[s].mode.push_back(id), t[s].len.push_back(len[size_t(id)]), t[s].stride.push_back(stride);
        stride *= len[size_t(id)];
        if (rng() % 10 == 0)
          stride += 1 + rng() % 3, gaps = true;
      }
    }
    if (!flatten(t[0], t[1], t[2], &p))
      continue;
    ++found, batches += p.batch > 1, padded += gaps;
    compare(t, p, rng);
  }
  CHECK(found > 5000 && batches > 500 && padded > 500);
  std::printf("PASS contractions as products: %d of 60000, %d batches, %d with gaps\n", found, batches, padded);
}
