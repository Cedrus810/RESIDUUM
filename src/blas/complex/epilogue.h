#pragma once
// alpha T + beta C for one complex element, host and device with the same bits:
//   p = alpha T:  re = fma(ar, Tr, -(ai Ti))   im = fma(ar, Ti, ai Tr)
//   q = beta C the same way;  D = p + q,  or p if beta = 0 (C is then not read)
#include "arithmetic/common/hd.h"
#include <cmath>
namespace residuum::blas {
struct Complex {
  double re, im;
};
RESIDUUM_HD Complex complex_times(const Complex &a, const Complex &t) {
#ifdef __CUDA_ARCH__
  return {__fma_rn(a.re, t.re, -__dmul_rn(a.im, t.im)), __fma_rn(a.re, t.im, __dmul_rn(a.im, t.re))};
#else
  return {std::fma(a.re, t.re, -(a.im * t.im)), std::fma(a.re, t.im, a.im * t.re)};
#endif
}
RESIDUUM_HD Complex complex_plus(const Complex &p, const Complex &q) {
#ifdef __CUDA_ARCH__
  return {__dadd_rn(p.re, q.re), __dadd_rn(p.im, q.im)};
#else
  return {p.re + q.re, p.im + q.im};
#endif
}
} // namespace residuum::blas
