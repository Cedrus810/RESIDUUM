#pragma once
// 64-bit index and size arithmetic shared by the DGEMM driver and its tests
// (B-book Task 16: no 32-bit products in offsets; byte counts are checked).
#include "arithmetic/common/hd.h"
namespace residuum::blas {
// Column-major element offset of (i, j) with leading dimension ld.
RESIDUUM_HD int64_t cm_offset(int64_t i, int64_t j, int64_t ld) {
  return i + j * ld;
}
// a * b for non-negative a, b; false if the product does not fit int64.
RESIDUUM_HD bool mul_nonneg(int64_t a, int64_t b, int64_t *out) {
  if (a < 0 || b < 0)
    return false;
  if (a != 0 && b > INT64_MAX / a)
    return false;
  *out = a * b;
  return true;
}
// Number of elements spanned by a column-major rows x cols view with leading
// dimension ld: (cols - 1) * ld + rows. rows, cols >= 1, ld >= rows.
RESIDUUM_HD bool cm_span(int64_t rows, int64_t cols, int64_t ld, int64_t *out) {
  int64_t body;
  if (rows < 1 || cols < 1 || ld < rows || !mul_nonneg(cols - 1, ld, &body) ||
      body > INT64_MAX - rows)
    return false;
  *out = body + rows;
  return true;
}
// Half sizes of one Strassen level. K halves are padded to the 16-byte rows the
// modular GEMM wants.
struct Halves {
  int64_t m, n, k;
};
inline Halves strassen_halves(int64_t m, int64_t n, int64_t k) {
  return {m / 2 + m % 2, n / 2 + n % 2, (k / 2 + k % 2 + 15) / 16 * 16};
}
// Device workspace of one emulated DGEMM, every slice 256-byte aligned. Shared
// by the driver and the planner, so planned and allocated sizes cannot differ.
// The exponents cover the whole problem and are common to all blocks and panels.
struct GemmShape {
  int64_t m, n, k;
  int s;
  int64_t block_m, block_n, block_k; // C block, and K panel encoded at a time
  bool global_residues = true;       // V0
  bool strassen = false;             // 7 half-size products, whole problem only
  int prepared = 0;                  // bit 0 / 1: the planes of A / B exist already
  int64_t copies = 0;                // binary64 transposes for the outlier path
  int group = 0; // strassen: moduli computed at a time, 0 = all. Fewer need less memory.
};
struct GemmLayout {
  int64_t a, b, exact_a, exact_b, umax_a, umax_b, flag_a, flag_b;
  int64_t planes_a, planes_b;
  int64_t residues; // V0 only
  int64_t panel;    // residues of one K panel, only if block_k < k
  int64_t folded;   // strassen in groups: residues of the quadrants of C, all moduli
  int64_t copies;
  int64_t bytes;
};
inline bool gemm_layout(const GemmShape &g, GemmLayout *out) {
  const int64_t limit = INT64_MAX / 8;
  int64_t bm = g.block_m, bn = g.block_n, bk = g.block_k, planes = g.s;
  if (g.m < 1 || g.n < 1 || g.k < 1 || g.s < 1 || g.m > limit || g.n > limit ||
      g.k > limit || g.copies < 0 || g.copies > limit || bm < 1 || bm > g.m ||
      bn < 1 || bn > g.n || bk < 1 || bk > g.k || (bk < g.k && bk % 128) ||
      (g.prepared & ~3) || g.group < 0 || g.group > g.s || (g.group && !g.strassen))
    return false;
  const bool whole = bm == g.m && bn == g.n && bk == g.k, panels = bk < g.k;
  if ((g.strassen && (!g.global_residues || g.copies || g.prepared || !whole)) ||
      (g.prepared && (!g.global_residues || !whole)) || (panels && !g.global_residues))
    return false;
  int64_t xr, yr, rr, fr = 0, off = 0;
  if (g.strassen) {
    const Halves h = strassen_halves(g.m, g.n, g.k);
    bm = h.m, bn = h.n, bk = h.k, planes = 7 * int64_t(g.group ? g.group : g.s);
    if (g.group && g.group < g.s && (!mul_nonneg(bm, bn, &fr) || !mul_nonneg(fr, 4 * int64_t(g.s), &fr)))
      return false;
  }
  if (!mul_nonneg(bm, bk, &xr) || !mul_nonneg(bk, bn, &yr) ||
      !mul_nonneg(bm, bn, &rr) || !mul_nonneg(xr, planes, &xr) ||
      !mul_nonneg(yr, planes, &yr) || !mul_nonneg(rr, planes, &rr))
    return false;
  bool ok = true;
  auto take = [&](int64_t bytes) {
    int64_t cur = off;
    if (!ok || bytes > INT64_MAX - 255 - off) {
      ok = false;
      return int64_t(0);
    }
    off += (bytes + 255) & ~int64_t(255);
    return cur;
  };
  out->a = take(g.m * 4);
  out->b = take(g.n * 4);
  out->exact_a = take(g.m);
  out->exact_b = take(g.n);
  out->umax_a = take(16);
  out->umax_b = take(16);
  out->flag_a = take(4);
  out->flag_b = take(4);
  out->planes_a = g.prepared & 1 ? 0 : take(xr);
  out->planes_b = g.prepared & 2 ? 0 : take(yr);
  out->residues = g.global_residues ? take(rr) : 0;
  out->panel = panels ? take(rr) : 0;
  out->folded = fr ? take(fr) : 0;
  out->copies = take(g.copies * 8);
  out->bytes = off;
  return ok;
}
} // namespace residuum::blas
