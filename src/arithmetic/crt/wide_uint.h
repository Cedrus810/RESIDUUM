#pragma once
#include "arithmetic/common/hd.h"
namespace residuum::arith {
template <int N> struct WideUint {
  uint32_t limb[N];
};
RESIDUUM_HD int compare(const uint32_t *a, const uint32_t *b, int n) {
  while (n) {
    --n;
    if (a[n] != b[n])
      return a[n] > b[n] ? 1 : -1;
  }
  return 0;
}
template <int N>
RESIDUUM_HD void mul_add_small(WideUint<N> &acc, const uint32_t *w,
                               uint32_t r) {
#ifdef __CUDA_ARCH__
  if constexpr (N == 1) {
    acc.limb[0] += w[0] * r;
    return;
  } else if constexpr (N == 2) {
    asm("mad.lo.cc.u32 %0, %2, %4, %0;\n\t"
        "madc.lo.u32   %1, %3, %4, %1;\n\t"
        "mad.hi.u32    %1, %2, %4, %1;"
        : "+r"(acc.limb[0]), "+r"(acc.limb[1])
        : "r"(w[0]), "r"(w[1]), "r"(r));
    return;
  } else if constexpr (N == 3) {
    asm("mad.lo.cc.u32  %0, %3, %6, %0;\n\t"
        "madc.lo.cc.u32 %1, %4, %6, %1;\n\t"
        "madc.lo.u32    %2, %5, %6, %2;\n\t"
        "mad.hi.cc.u32  %1, %3, %6, %1;\n\t"
        "madc.hi.u32    %2, %4, %6, %2;"
        : "+r"(acc.limb[0]), "+r"(acc.limb[1]), "+r"(acc.limb[2])
        : "r"(w[0]), "r"(w[1]), "r"(w[2]), "r"(r));
    return;
  } else if constexpr (N == 4) {
    asm("mad.lo.cc.u32  %0, %4, %8, %0;\n\t"
        "madc.lo.cc.u32 %1, %5, %8, %1;\n\t"
        "madc.lo.cc.u32 %2, %6, %8, %2;\n\t"
        "madc.lo.u32    %3, %7, %8, %3;\n\t"
        "mad.hi.cc.u32  %1, %4, %8, %1;\n\t"
        "madc.hi.cc.u32 %2, %5, %8, %2;\n\t"
        "madc.hi.u32    %3, %6, %8, %3;"
        : "+r"(acc.limb[0]), "+r"(acc.limb[1]), "+r"(acc.limb[2]), "+r"(acc.limb[3])
        : "r"(w[0]), "r"(w[1]), "r"(w[2]), "r"(w[3]), "r"(r));
    return;
  } else if constexpr (N == 5) {
    asm("mad.lo.cc.u32  %0, %5, %10, %0;\n\t"
        "madc.lo.cc.u32 %1, %6, %10, %1;\n\t"
        "madc.lo.cc.u32 %2, %7, %10, %2;\n\t"
        "madc.lo.cc.u32 %3, %8, %10, %3;\n\t"
        "madc.lo.u32    %4, %9, %10, %4;\n\t"
        "mad.hi.cc.u32  %1, %5, %10, %1;\n\t"
        "madc.hi.cc.u32 %2, %6, %10, %2;\n\t"
        "madc.hi.cc.u32 %3, %7, %10, %3;\n\t"
        "madc.hi.u32    %4, %8, %10, %4;"
        : "+r"(acc.limb[0]), "+r"(acc.limb[1]), "+r"(acc.limb[2]), "+r"(acc.limb[3]),
          "+r"(acc.limb[4])
        : "r"(w[0]), "r"(w[1]), "r"(w[2]), "r"(w[3]), "r"(w[4]), "r"(r));
    return;
  } else if constexpr (N == 6) {
    asm("mad.lo.cc.u32  %0, %6, %12, %0;\n\t"
        "madc.lo.cc.u32 %1, %7, %12, %1;\n\t"
        "madc.lo.cc.u32 %2, %8, %12, %2;\n\t"
        "madc.lo.cc.u32 %3, %9, %12, %3;\n\t"
        "madc.lo.cc.u32 %4, %10, %12, %4;\n\t"
        "madc.lo.u32    %5, %11, %12, %5;\n\t"
        "mad.hi.cc.u32  %1, %6, %12, %1;\n\t"
        "madc.hi.cc.u32 %2, %7, %12, %2;\n\t"
        "madc.hi.cc.u32 %3, %8, %12, %3;\n\t"
        "madc.hi.cc.u32 %4, %9, %12, %4;\n\t"
        "madc.hi.u32    %5, %10, %12, %5;"
        : "+r"(acc.limb[0]), "+r"(acc.limb[1]), "+r"(acc.limb[2]), "+r"(acc.limb[3]),
          "+r"(acc.limb[4]), "+r"(acc.limb[5])
        : "r"(w[0]), "r"(w[1]), "r"(w[2]), "r"(w[3]), "r"(w[4]), "r"(w[5]), "r"(r));
    return;
  } else if constexpr (N == 7) {
    asm("mad.lo.cc.u32  %0, %7, %14, %0;\n\t"
        "madc.lo.cc.u32 %1, %8, %14, %1;\n\t"
        "madc.lo.cc.u32 %2, %9, %14, %2;\n\t"
        "madc.lo.cc.u32 %3, %10, %14, %3;\n\t"
        "madc.lo.cc.u32 %4, %11, %14, %4;\n\t"
        "madc.lo.cc.u32 %5, %12, %14, %5;\n\t"
        "madc.lo.u32    %6, %13, %14, %6;\n\t"
        "mad.hi.cc.u32  %1, %7, %14, %1;\n\t"
        "madc.hi.cc.u32 %2, %8, %14, %2;\n\t"
        "madc.hi.cc.u32 %3, %9, %14, %3;\n\t"
        "madc.hi.cc.u32 %4, %10, %14, %4;\n\t"
        "madc.hi.cc.u32 %5, %11, %14, %5;\n\t"
        "madc.hi.u32    %6, %12, %14, %6;"
        : "+r"(acc.limb[0]), "+r"(acc.limb[1]), "+r"(acc.limb[2]), "+r"(acc.limb[3]),
          "+r"(acc.limb[4]), "+r"(acc.limb[5]), "+r"(acc.limb[6])
        : "r"(w[0]), "r"(w[1]), "r"(w[2]), "r"(w[3]), "r"(w[4]), "r"(w[5]), "r"(w[6]), "r"(r));
    return;
  }
#endif
  uint64_t carry = 0;
  for (int i = 0; i < N; ++i) {
    carry += uint64_t(w[i]) * r + acc.limb[i];
    acc.limb[i] = uint32_t(carry);
    carry >>= 32;
  }
}
// Same as mul_add_small<N> when w[N - 1] == 0 (always true when P < 2^(32*(N-1))).
template <int N>
RESIDUUM_HD void mul_add_small_short(WideUint<N> &acc, const uint32_t *w,
                                     uint32_t r) {
#ifdef __CUDA_ARCH__
  if constexpr (N == 2) {
    asm("mad.lo.cc.u32 %0, %2, %3, %0;\n\t"
        "addc.u32      %1, %1, 0;\n\t"
        "mad.hi.u32    %1, %2, %3, %1;"
        : "+r"(acc.limb[0]), "+r"(acc.limb[1])
        : "r"(w[0]), "r"(r));
    return;
  } else if constexpr (N == 3) {
    asm("mad.lo.cc.u32  %0, %3, %5, %0;\n\t"
        "madc.lo.cc.u32 %1, %4, %5, %1;\n\t"
        "addc.u32       %2, %2, 0;\n\t"
        "mad.hi.cc.u32  %1, %3, %5, %1;\n\t"
        "madc.hi.u32    %2, %4, %5, %2;"
        : "+r"(acc.limb[0]), "+r"(acc.limb[1]), "+r"(acc.limb[2])
        : "r"(w[0]), "r"(w[1]), "r"(r));
    return;
  } else if constexpr (N == 4) {
    asm("mad.lo.cc.u32  %0, %4, %7, %0;\n\t"
        "madc.lo.cc.u32 %1, %5, %7, %1;\n\t"
        "madc.lo.cc.u32 %2, %6, %7, %2;\n\t"
        "addc.u32       %3, %3, 0;\n\t"
        "mad.hi.cc.u32  %1, %4, %7, %1;\n\t"
        "madc.hi.cc.u32 %2, %5, %7, %2;\n\t"
        "madc.hi.u32    %3, %6, %7, %3;"
        : "+r"(acc.limb[0]), "+r"(acc.limb[1]), "+r"(acc.limb[2]), "+r"(acc.limb[3])
        : "r"(w[0]), "r"(w[1]), "r"(w[2]), "r"(r));
    return;
  } else if constexpr (N == 5) {
    asm("mad.lo.cc.u32  %0, %5, %9, %0;\n\t"
        "madc.lo.cc.u32 %1, %6, %9, %1;\n\t"
        "madc.lo.cc.u32 %2, %7, %9, %2;\n\t"
        "madc.lo.cc.u32 %3, %8, %9, %3;\n\t"
        "addc.u32       %4, %4, 0;\n\t"
        "mad.hi.cc.u32  %1, %5, %9, %1;\n\t"
        "madc.hi.cc.u32 %2, %6, %9, %2;\n\t"
        "madc.hi.cc.u32 %3, %7, %9, %3;\n\t"
        "madc.hi.u32    %4, %8, %9, %4;"
        : "+r"(acc.limb[0]), "+r"(acc.limb[1]), "+r"(acc.limb[2]), "+r"(acc.limb[3]),
          "+r"(acc.limb[4])
        : "r"(w[0]), "r"(w[1]), "r"(w[2]), "r"(w[3]), "r"(r));
    return;
  } else if constexpr (N == 6) {
    asm("mad.lo.cc.u32  %0, %6, %11, %0;\n\t"
        "madc.lo.cc.u32 %1, %7, %11, %1;\n\t"
        "madc.lo.cc.u32 %2, %8, %11, %2;\n\t"
        "madc.lo.cc.u32 %3, %9, %11, %3;\n\t"
        "madc.lo.cc.u32 %4, %10, %11, %4;\n\t"
        "addc.u32       %5, %5, 0;\n\t"
        "mad.hi.cc.u32  %1, %6, %11, %1;\n\t"
        "madc.hi.cc.u32 %2, %7, %11, %2;\n\t"
        "madc.hi.cc.u32 %3, %8, %11, %3;\n\t"
        "madc.hi.cc.u32 %4, %9, %11, %4;\n\t"
        "madc.hi.u32    %5, %10, %11, %5;"
        : "+r"(acc.limb[0]), "+r"(acc.limb[1]), "+r"(acc.limb[2]), "+r"(acc.limb[3]),
          "+r"(acc.limb[4]), "+r"(acc.limb[5])
        : "r"(w[0]), "r"(w[1]), "r"(w[2]), "r"(w[3]), "r"(w[4]), "r"(r));
    return;
  } else if constexpr (N == 7) {
    asm("mad.lo.cc.u32  %0, %7, %13, %0;\n\t"
        "madc.lo.cc.u32 %1, %8, %13, %1;\n\t"
        "madc.lo.cc.u32 %2, %9, %13, %2;\n\t"
        "madc.lo.cc.u32 %3, %10, %13, %3;\n\t"
        "madc.lo.cc.u32 %4, %11, %13, %4;\n\t"
        "madc.lo.cc.u32 %5, %12, %13, %5;\n\t"
        "addc.u32       %6, %6, 0;\n\t"
        "mad.hi.cc.u32  %1, %7, %13, %1;\n\t"
        "madc.hi.cc.u32 %2, %8, %13, %2;\n\t"
        "madc.hi.cc.u32 %3, %9, %13, %3;\n\t"
        "madc.hi.cc.u32 %4, %10, %13, %4;\n\t"
        "madc.hi.cc.u32 %5, %11, %13, %5;\n\t"
        "madc.hi.u32    %6, %12, %13, %6;"
        : "+r"(acc.limb[0]), "+r"(acc.limb[1]), "+r"(acc.limb[2]), "+r"(acc.limb[3]),
          "+r"(acc.limb[4]), "+r"(acc.limb[5]), "+r"(acc.limb[6])
        : "r"(w[0]), "r"(w[1]), "r"(w[2]), "r"(w[3]), "r"(w[4]), "r"(w[5]), "r"(r));
    return;
  }
#endif
  mul_add_small(acc, w, r);
}
template <int N>
RESIDUUM_HD WideUint<N> difference(const uint32_t *a, const uint32_t *b) {
  WideUint<N> out{};
#ifdef __CUDA_ARCH__
  if constexpr (N == 1) {
    out.limb[0] = a[0] - b[0];
    return out;
  } else if constexpr (N == 2) {
    asm("sub.cc.u32 %0, %2, %4;\n\t"
        "subc.u32   %1, %3, %5;"
        : "=r"(out.limb[0]), "=r"(out.limb[1])
        : "r"(a[0]), "r"(a[1]), "r"(b[0]), "r"(b[1]));
    return out;
  } else if constexpr (N == 3) {
    asm("sub.cc.u32  %0, %3, %6;\n\t"
        "subc.cc.u32 %1, %4, %7;\n\t"
        "subc.u32    %2, %5, %8;"
        : "=r"(out.limb[0]), "=r"(out.limb[1]), "=r"(out.limb[2])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(b[0]), "r"(b[1]), "r"(b[2]));
    return out;
  } else if constexpr (N == 4) {
    asm("sub.cc.u32  %0, %4, %8;\n\t"
        "subc.cc.u32 %1, %5, %9;\n\t"
        "subc.cc.u32 %2, %6, %10;\n\t"
        "subc.u32    %3, %7, %11;"
        : "=r"(out.limb[0]), "=r"(out.limb[1]), "=r"(out.limb[2]), "=r"(out.limb[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(b[2]), "r"(b[3]));
    return out;
  } else if constexpr (N == 5) {
    asm("sub.cc.u32  %0, %5, %10;\n\t"
        "subc.cc.u32 %1, %6, %11;\n\t"
        "subc.cc.u32 %2, %7, %12;\n\t"
        "subc.cc.u32 %3, %8, %13;\n\t"
        "subc.u32    %4, %9, %14;"
        : "=r"(out.limb[0]), "=r"(out.limb[1]), "=r"(out.limb[2]), "=r"(out.limb[3]),
          "=r"(out.limb[4])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(a[4]), "r"(b[0]), "r"(b[1]), "r"(b[2]),
          "r"(b[3]), "r"(b[4]));
    return out;
  } else if constexpr (N == 6) {
    asm("sub.cc.u32  %0, %6, %12;\n\t"
        "subc.cc.u32 %1, %7, %13;\n\t"
        "subc.cc.u32 %2, %8, %14;\n\t"
        "subc.cc.u32 %3, %9, %15;\n\t"
        "subc.cc.u32 %4, %10, %16;\n\t"
        "subc.u32    %5, %11, %17;"
        : "=r"(out.limb[0]), "=r"(out.limb[1]), "=r"(out.limb[2]), "=r"(out.limb[3]),
          "=r"(out.limb[4]), "=r"(out.limb[5])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(a[4]), "r"(a[5]), "r"(b[0]), "r"(b[1]),
          "r"(b[2]), "r"(b[3]), "r"(b[4]), "r"(b[5]));
    return out;
  } else if constexpr (N == 7) {
    asm("sub.cc.u32  %0, %7, %14;\n\t"
        "subc.cc.u32 %1, %8, %15;\n\t"
        "subc.cc.u32 %2, %9, %16;\n\t"
        "subc.cc.u32 %3, %10, %17;\n\t"
        "subc.cc.u32 %4, %11, %18;\n\t"
        "subc.cc.u32 %5, %12, %19;\n\t"
        "subc.u32    %6, %13, %20;"
        : "=r"(out.limb[0]), "=r"(out.limb[1]), "=r"(out.limb[2]), "=r"(out.limb[3]),
          "=r"(out.limb[4]), "=r"(out.limb[5]), "=r"(out.limb[6])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(a[4]), "r"(a[5]), "r"(a[6]), "r"(b[0]),
          "r"(b[1]), "r"(b[2]), "r"(b[3]), "r"(b[4]), "r"(b[5]), "r"(b[6]));
    return out;
  }
#endif
  uint64_t borrow = 0;
  for (int i = 0; i < N; ++i) {
    uint64_t d = uint64_t(a[i]) - b[i] - borrow;
    out.limb[i] = uint32_t(d);
    borrow = d >> 63;
  }
  return out;
}
// The table guarantees S < P*sum_pm1 < 2^(32N). For each binary
// quotient digit, P*bit <= P*sum_pm1 fits, and we only subtract
// from a larger or equal S. Finally 0 <= S < P so P-S also fits.
template <int N>
RESIDUUM_HD bool mod_center(WideUint<N> &s, const uint32_t *P,
                            uint32_t sum_pm1) {
  uint32_t bit = 1;
  while (bit <= sum_pm1 / 2)
    bit *= 2;
  for (; bit; bit >>= 1) {
    WideUint<N> d{};
    mul_add_small(d, P, bit);
    if (compare(s.limb, d.limb, N) >= 0)
      s = difference<N>(s.limb, d.limb);
  }
  auto complement = difference<N>(P, s.limb);
  if (compare(s.limb, complement.limb, N) <= 0)
    return false;
  s = complement;
  return true;
}
} // namespace residuum::arith
