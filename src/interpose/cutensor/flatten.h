#pragma once
// A tensor contraction C = sum A B as one matrix product or a strided batch of them, without
// moving any data: indices that lie next to each other in both tensors they occur in are taken
// as one. Pure host functions.
#include <algorithm>
#include <cstdint>
#include <vector>
namespace residuum::interpose {
struct Tensor {
  std::vector<int64_t> len, stride; // in elements
  std::vector<int32_t> mode;
};
// C_b = op(A_b) op(B_b), column-major, X_b = X + b * sx. swapped: A and B change places.
struct Product {
  bool swapped, ta, tb;
  int64_t m, n, k, lda, ldb, ldc, sa, sb, sc, batch;
};
namespace detail {
struct Dim {
  int64_t len, a, b, c; // strides, 0 = not in this tensor
};
// Joins what is contiguous in all tensors that have the group.
inline std::vector<Dim> join(std::vector<Dim> g) {
  std::sort(g.begin(), g.end(), [](const Dim &x, const Dim &y) {
    return x.a != y.a ? x.a < y.a : x.b != y.b ? x.b < y.b : x.c < y.c;
  });
  std::vector<Dim> out;
  for (const Dim &d : g) {
    if (!out.empty()) {
      Dim &l = out.back();
      if (d.a == l.a * l.len && d.b == l.b * l.len && d.c == l.c * l.len) {
        l.len *= d.len;
        continue;
      }
    }
    out.push_back(d);
  }
  return out;
}
inline bool orient(const Dim &m, const Dim &n, const Dim &k, const Dim &batch, Product *p) {
  *p = {false, false, false, m.len, n.len, k.len, 0, 0, 0, batch.a, batch.b, batch.c, batch.len};
  if (m.a == 1 && k.a >= m.len)
    p->lda = k.a;
  else if (k.a == 1 && m.a >= k.len)
    p->ta = true, p->lda = m.a;
  else
    return false;
  if (k.b == 1 && n.b >= k.len)
    p->ldb = n.b;
  else if (n.b == 1 && k.b >= n.len)
    p->tb = true, p->ldb = k.b;
  else
    return false;
  p->ldc = n.c;
  return m.c == 1 && n.c >= m.len && (batch.len == 1 || batch.c >= (n.len - 1) * n.c + m.len);
}
} // namespace detail
// False: it is no such product. Products with a vector are left alone, they are limited by
// memory bandwidth. Of several ways the one with the fewest members is taken.
inline bool flatten(const Tensor &A, const Tensor &B, const Tensor &C, Product *out) {
  using detail::Dim;
  struct Mode {
    int32_t id;
    Dim d;
  };
  std::vector<Mode> all;
  const Tensor *const tensors[] = {&A, &B, &C};
  int64_t Dim::*const strides[] = {&Dim::a, &Dim::b, &Dim::c};
  for (int t = 0; t < 3; ++t)
    for (size_t i = 0; i < tensors[t]->mode.size(); ++i) {
      const int64_t len = tensors[t]->len[i], stride = tensors[t]->stride[i];
      if (len < 1 || (len > 1 && stride < 1))
        return false;
      auto at = std::find_if(all.begin(), all.end(), [&](const Mode &x) { return x.id == tensors[t]->mode[i]; });
      if (at == all.end())
        at = all.insert(all.end(), {tensors[t]->mode[i], {len, 0, 0, 0}});
      if (at->d.len != len || at->d.*strides[t]) // different lengths, or twice in one tensor
        return false;
      at->d.*strides[t] = len > 1 ? stride : 1;
    }
  std::vector<Dim> m, n, k, batch;
  for (const Mode &x : all) {
    const Dim &d = x.d;
    if (d.len == 1)
      continue;
    if (d.a && d.b && d.c)
      batch.push_back(d);
    else if (d.a && d.b)
      k.push_back(d);
    else if (d.a && d.c)
      m.push_back(d);
    else if (d.b && d.c)
      n.push_back(d);
    else
      return false; // summed over one tensor alone
  }
  m = detail::join(m), n = detail::join(n), k = detail::join(k), batch = detail::join(batch);
  if (m.empty() || n.empty() || k.size() != 1 || m.size() + n.size() + batch.size() > 3)
    return false;
  bool found = false;
  // One index too many is the batch: a member then has the same B (or A) as the others.
  for (size_t i = 0; i < m.size(); ++i)
    for (size_t j = 0; j < n.size(); ++j) {
      const Dim members = !batch.empty() ? batch[0] : m.size() == 2 ? m[1 - i] : n.size() == 2 ? n[1 - j] : Dim{1, 0, 0, 0};
      const auto mirror = [](Dim d) { return std::swap(d.a, d.b), d; };
      Product p;
      if (!detail::orient(m[i], n[j], k[0], members, &p)) {
        if (!detail::orient(mirror(n[j]), mirror(m[i]), mirror(k[0]), mirror(members), &p))
          continue;
        p.swapped = true;
      }
      if (!found || p.batch < out->batch)
        *out = p, found = true;
    }
  return found;
}
} // namespace residuum::interpose
