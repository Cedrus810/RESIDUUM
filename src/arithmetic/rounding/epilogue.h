#pragma once
// alpha/beta epilogue (B-book Task 17, U4 default: rounded product + native
// binary64 epilogue). T is the single-RNE packed product pack_rne(Z, a_i+b_j).
// Operation order is locked so host (std::fma, IEEE mul) and device
// (__fma_rn, __dmul_rn) give bit-identical results:
//   mode 0 (alpha == 1, beta == 0): D = T                     (no FP64 op)
//   mode 1 (alpha != 0, beta == 0): D = fl(alpha * T)
//   mode 2 (alpha != 0, beta != 0): D = fma(alpha, T, fl(beta * C))
// alpha == 0 (or K == 0) never reaches this header: the driver handles it
// without touching A/B (see blas/gemm/epilogue.cu).
#include "arithmetic/common/hd.h"
#include <bit>
#include <cmath>
namespace residuum::arith {
struct Epilogue {
  int mode = 0;
  double alpha = 1.0, beta = 0.0;
};
// Comparisons are IEEE ==, so -0.0 counts as zero and NaN never does.
RESIDUUM_HD Epilogue make_epilogue(double alpha, double beta) {
  int mode = beta != 0.0 ? 2 : (alpha == 1.0 ? 0 : 1);
  return {mode, alpha, beta};
}
template <int Mode>
RESIDUUM_HD uint64_t epilogue_apply(const Epilogue &e, uint64_t t,
                                    uint64_t c_old) {
  if constexpr (Mode == 0) {
    (void)e;
    (void)c_old;
    return t;
  } else {
#ifdef __CUDA_ARCH__
    double tv = __longlong_as_double(static_cast<long long>(t));
    double r;
    if constexpr (Mode == 1)
      r = __dmul_rn(e.alpha, tv);
    else
      r = __fma_rn(e.alpha, tv,
                   __dmul_rn(e.beta, __longlong_as_double(
                                         static_cast<long long>(c_old))));
    return static_cast<uint64_t>(__double_as_longlong(r));
#else
    double tv = std::bit_cast<double>(t);
    double r;
    if constexpr (Mode == 1) {
      r = e.alpha * tv;
    } else {
      r = std::fma(e.alpha, tv, e.beta * std::bit_cast<double>(c_old));
    }
    return std::bit_cast<uint64_t>(r);
#endif
  }
}
// Host dispatch for references and tests (host-only, no __device__).
inline uint64_t epilogue_apply_host(const Epilogue &e, uint64_t t,
                                    uint64_t c_old) {
  switch (e.mode) {
  case 0:
    return epilogue_apply<0>(e, t, c_old);
  case 1:
    return epilogue_apply<1>(e, t, c_old);
  default:
    return epilogue_apply<2>(e, t, c_old);
  }
}
} // namespace residuum::arith
