// fac * (-2 theta)^n * F_n(theta * rr), n = 0..M, in residuum::df64, for the J kernels.
// T < 48: F_M by a Taylor series about the nearest i/8, the lower ones downwards (all terms positive).
// Above: exp(-T) is negligible, and the ratio of neighbours is -(2n-1)/rr; formed directly, because
// F_n itself would leave the range of single precision.
// Coefficients are const, not constexpr: see the note in df64.cuh.
#pragma once
#include <residuum/df64.cuh>
#if defined(__CUDACC__)
#define BOYS_TABLE_QUALIFIER static __device__
#define BOYS_FN __device__ __forceinline__
#else
#define BOYS_TABLE_QUALIFIER static
#define BOYS_FN inline
#endif
#ifdef BOYS_LARGE // orders up to 16, for the general kernel
#include "boys_table_23.inc"
#else
#include "boys_table_12.inc"
#endif

namespace mddf {
using residuum::df64;

// a + b * u / k for u with |u| <= 1/16: Horner steps 4..1, started in single precision
BOYS_FN df64 taylor(const df64 *c, df64 u) {
  const float x = u.hi;
  float p = residuum::detail::fma_rn(c[7].hi * x, 1.0f / 7.0f, c[6].hi);
  p = residuum::detail::fma_rn(p * x, 1.0f / 6.0f, c[5].hi);
  const df64 third{3.333333432674407958984375e-01f, -9.934107462565104e-09f};
  df64 s = residuum::fma(df64{p * 0.2f, 0.0f}, u, c[4]);
  s = residuum::fma(df64{s.hi * 0.25f, s.lo * 0.25f}, u, c[3]);
  s = residuum::fma(s * third, u, c[2]);
  s = residuum::fma(df64{s.hi * 0.5f, s.lo * 0.5f}, u, c[1]);
  return residuum::fma(s, u, c[0]);
}
// exp(u) - series, |u| <= 1/16
BOYS_FN df64 small_exp(df64 u) {
  const df64 one{1.0f, 0.0f};
  const df64 c[8] = {one, one, one, one, one, one, one, one};
  return taylor(c, u);
}

template <int M> BOYS_FN void boys(df64 *g, df64 theta, df64 rr, df64 fac) {
  static_assert(M + 7 <= BOYS_JMAX);
  const df64 T = theta * rr;
  if (T.hi < 48.0f) {
    const int i = int(T.hi * 8.0f + 0.5f);
    const df64 *row = kBoysTable + i * BOYS_ROW;
    const df64 u = df64{float(i) * 0.125f, 0.0f} - T; // F_n' = -F_{n+1}
    g[M] = taylor(row + 1 + M, u);
    if (M > 0) {
      const df64 e = row[0] * small_exp(u), T2{2.0f * T.hi, 2.0f * T.lo};
      for (int n = M; n > 0; --n) {
        const float d = float(2 * n - 1), r = 1.0f / d;
        const df64 inv{r, residuum::detail::fma_rn(-d, r, 1.0f) * r};
        g[n - 1] = n == 1 ? residuum::fma(T2, g[n], e) : residuum::fma(T2, g[n], e) * inv;
      }
      const df64 a{-2.0f * theta.hi, -2.0f * theta.lo};
      g[0] = g[0] * fac;
      for (int n = 1; n <= M; ++n) {
        fac = fac * a;
        g[n] = g[n] * fac;
      }
    } else {
      g[0] = g[0] * fac;
    }
    return;
  }
  const df64 y = residuum::rsqrt(T);
  g[0] = fac * y * df64{8.86226952075958251953e-01f, -2.66232001362603706987e-08f};
  if (M > 0) {
    const df64 q = theta * (y * y); // 1/rr
    for (int n = 1; n <= M; ++n)
      g[n] = g[n - 1] * residuum::mul_f(q, float(1 - 2 * n));
  }
}

// The same with M known at run time, g[n * stride]. Subtracts from g if asked.
BOYS_FN void boys_n(df64 *g, int stride, int M, df64 theta, df64 rr, df64 fac, bool subtract) {
  const df64 T = theta * rr, a{-2.0f * theta.hi, -2.0f * theta.lo};
  if (T.hi < 48.0f) {
    const int i = int(T.hi * 8.0f + 0.5f);
    const df64 *row = kBoysTable + i * BOYS_ROW;
    const df64 u = df64{float(i) * 0.125f, 0.0f} - T;
    df64 F = taylor(row + 1 + M, u);
    const df64 e = row[0] * small_exp(u), T2{2.0f * T.hi, 2.0f * T.lo}, inv_a = df64{1.0f, 0.0f} / a;
    df64 p = fac; // fac * a^n
    for (int n = 0; n < M; ++n) p = p * a;
    for (int n = M;; --n) {
      const df64 v = F * (n == 0 ? fac : p);
      g[n * stride] = subtract ? g[n * stride] - v : v;
      if (n == 0) break;
      const float d = float(2 * n - 1), r = 1.0f / d;
      const df64 inv{r, residuum::detail::fma_rn(-d, r, 1.0f) * r};
      F = residuum::fma(T2, F, e) * inv;
      p = p * inv_a;
    }
    return;
  }
  const df64 y = residuum::rsqrt(T), q = theta * (y * y); // 1/rr
  df64 v = fac * y * df64{8.86226952075958251953e-01f, -2.66232001362603706987e-08f};
  // exp(-T) still matters to the high orders just above 48
  df64 p = T.hi < 80.0f ? fac * residuum::exp(-T) : df64{0.0f, 0.0f};
  for (int n = 0;; ++n) {
    g[n * stride] = subtract ? g[n * stride] - v : v;
    if (n == M) break;
    v = (residuum::mul_f(v, float(-1 - 2 * n)) + p) * q;
    p = p * a;
  }
}

BOYS_FN void boys_fn_n(df64 *g, int stride, int M, df64 theta, df64 rr, double omega, df64 fac) {
  if (omega <= 0) boys_n(g, stride, M, theta, rr, fac, false);
  if (omega != 0) {
    const df64 o2(omega * omega);
    const df64 w = o2 / (o2 + theta);
    boys_n(g, stride, M, theta * w, rr, fac * residuum::sqrt(w), omega < 0);
  }
}

// boys_fn of gpu4pyscf: with range separation theta becomes theta * w and fac becomes fac * sqrt(w)
template <int M> BOYS_FN void boys_fn(df64 *g, df64 theta, df64 rr, double omega, df64 fac) {
  if (omega == 0) {
    boys<M>(g, theta, rr, fac);
    return;
  }
  const df64 o2(omega * omega);
  const df64 w = o2 / (o2 + theta);
  if (omega > 0) {
    boys<M>(g, theta * w, rr, fac * residuum::sqrt(w));
    return;
  }
  df64 h[M + 1];
  boys<M>(g, theta, rr, fac);
  boys<M>(h, theta * w, rr, fac * residuum::sqrt(w));
  for (int n = 0; n <= M; ++n)
    g[n] = g[n] - h[n];
}
} // namespace mddf
