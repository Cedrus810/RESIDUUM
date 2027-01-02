// residuum/df64.cuh — Class-2 (non-GEMM) SIMT FP64 emulation via double-float (float2).
//
// Target: consumer NVIDIA GPUs (e.g. SM120 / RTX 5090) where FP32 SIMT throughput is ~50-64x
// native FP64, and non-GEMM FP64-pipe-bound kernels (e.g. two-electron integrals, Boys function,
// Rys recurrences) cannot use Tensor Cores.
//
// Precision: ~47-48 bits of significand (~14 decimal digits), 8 bytes (same register footprint as
// double: 2 x 32-bit registers). All arithmetic and elementary ops (add, sub, mul, fma, div, sqrt,
// rsqrt, exp) execute strictly in FP32 SIMT with ZERO FP64 instructions.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__CUDACC__)
#define RESIDUUM_DF_HD __host__ __device__ __forceinline__
#else
#define RESIDUUM_DF_HD inline
#endif

namespace residuum {

namespace detail {

RESIDUUM_DF_HD float fadd_rn(float a, float b) {
#if defined(__CUDA_ARCH__)
  return __fadd_rn(a, b);
#else
  return a + b;
#endif
}

RESIDUUM_DF_HD float fsub_rn(float a, float b) {
#if defined(__CUDA_ARCH__)
  return __fsub_rn(a, b);
#else
  return a - b;
#endif
}

RESIDUUM_DF_HD float fmul_rn(float a, float b) {
#if defined(__CUDA_ARCH__)
  return __fmul_rn(a, b);
#else
  return a * b;
#endif
}

RESIDUUM_DF_HD float fma_rn(float a, float b, float c) {
#if defined(__CUDA_ARCH__)
  return __fmaf_rn(a, b, c);
#else
  return std::fmaf(a, b, c);
#endif
}

RESIDUUM_DF_HD float fdiv_rn(float a, float b) {
#if defined(__CUDA_ARCH__)
  return __fdiv_rn(a, b);
#else
  return a / b;
#endif
}

RESIDUUM_DF_HD float frsqrt_approx(float a) {
#if defined(__CUDA_ARCH__)
  return rsqrtf(a);
#else
  return 1.0f / std::sqrt(a);
#endif
}

RESIDUUM_DF_HD float d2f_rn(double x) {
#if defined(__CUDA_ARCH__)
  return __double2float_rn(x);
#else
  return static_cast<float>(x);
#endif
}

// Knuth's error-free TwoSum: s + e = a + b exactly (no magnitude assumption).
RESIDUUM_DF_HD void two_sum(float a, float b, float &s, float &e) {
  s = fadd_rn(a, b);
  float v = fsub_rn(s, a);
  e = fadd_rn(fsub_rn(a, fsub_rn(s, v)), fsub_rn(b, v));
}

// Dekker's QuickTwoSum: s + e = a + b exactly when |a| >= |b|.
RESIDUUM_DF_HD void quick_two_sum(float a, float b, float &s, float &e) {
  s = fadd_rn(a, b);
  e = fsub_rn(b, fsub_rn(s, a));
}

// Error-free TwoProd using hardware FMA: p + e = a * b exactly.
RESIDUUM_DF_HD void two_prod(float a, float b, float &p, float &e) {
  p = fmul_rn(a, b);
  e = fma_rn(a, b, -p);
}

} // namespace detail

struct alignas(8) df64 {
  float hi;
  float lo;

  df64() = default;
  RESIDUUM_DF_HD constexpr df64(float h, float l) : hi(h), lo(l) {}
  RESIDUUM_DF_HD constexpr explicit df64(float x) : hi(x), lo(0.0f) {}
  RESIDUUM_DF_HD explicit df64(double x) {
    // Bit-level split of binary64 into (hi, lo) with ZERO FP64 arithmetic instructions.
    uint64_t u;
#if defined(__CUDA_ARCH__)
    u = static_cast<uint64_t>(__double_as_longlong(x));
#else
    std::memcpy(&u, &x, sizeof(u));
#endif
    uint32_t sign = static_cast<uint32_t>(u >> 63);
    int32_t exp = static_cast<int32_t>((u >> 52) & 0x7ffu) - 1023;
    if (exp >= -74 && exp <= 126) {
      uint32_t hi_bits = (sign << 31) | (static_cast<uint32_t>(exp + 127) << 23) |
                         static_cast<uint32_t>((u >> 29) & 0x7fffffu);
      uint32_t m_lo = static_cast<uint32_t>(u & 0x1fffffffu);
      uint32_t scale_bits = (sign << 31) | (static_cast<uint32_t>(exp + 75) << 23);
      float s_lo;
#if defined(__CUDA_ARCH__)
      hi = __uint_as_float(hi_bits);
      s_lo = __uint_as_float(scale_bits);
#else
      std::memcpy(&hi, &hi_bits, 4);
      std::memcpy(&s_lo, &scale_bits, 4);
#endif
      lo = detail::fmul_rn(static_cast<float>(m_lo), s_lo);
    } else {
      hi = detail::d2f_rn(x);
      lo = 0.0f;
    }
  }
  RESIDUUM_DF_HD explicit df64(int x)
      : hi(static_cast<float>(x)), // may round up to 2^31, which is no int
        lo(static_cast<float>(static_cast<int64_t>(x) - static_cast<int64_t>(static_cast<float>(x)))) {}

  RESIDUUM_DF_HD static df64 from_double(double x) { return df64(x); }
  RESIDUUM_DF_HD double to_double() const { return static_cast<double>(hi) + static_cast<double>(lo); }
  // Rounded: hi alone is cut, not rounded, after the conversion from double.
  RESIDUUM_DF_HD float to_float() const { return detail::fadd_rn(hi, lo); }

  RESIDUUM_DF_HD df64 operator-() const { return {-hi, -lo}; }
  RESIDUUM_DF_HD df64 operator+() const { return *this; }
};

// ---------------- Core Arithmetic (0 FP64 instructions) ----------------

RESIDUUM_DF_HD df64 operator+(df64 a, df64 b) {
  float s, e;
  detail::two_sum(a.hi, b.hi, s, e);
  e = detail::fadd_rn(e, detail::fadd_rn(a.lo, b.lo));
  float hi, lo;
  detail::quick_two_sum(s, e, hi, lo);
  return {hi, lo};
}

RESIDUUM_DF_HD df64 operator-(df64 a, df64 b) {
  return a + (-b);
}

RESIDUUM_DF_HD df64 operator*(df64 a, df64 b) {
  float p, e;
  detail::two_prod(a.hi, b.hi, p, e);
  e = detail::fma_rn(a.hi, b.lo, e);
  e = detail::fma_rn(a.lo, b.hi, e);
  float hi, lo;
  detail::quick_two_sum(p, e, hi, lo);
  return {hi, lo};
}

// Fast fused multiply-add: skips intermediate renormalization between mul and add.
RESIDUUM_DF_HD df64 fma(df64 a, df64 b, df64 c) {
  float p, pe;
  detail::two_prod(a.hi, b.hi, p, pe);
  pe = detail::fma_rn(a.hi, b.lo, pe);
  pe = detail::fma_rn(a.lo, b.hi, pe);
  float s, se;
  detail::two_sum(p, c.hi, s, se);
  se = detail::fadd_rn(se, detail::fadd_rn(pe, c.lo));
  float hi, lo;
  detail::quick_two_sum(s, se, hi, lo);
  return {hi, lo};
}

// Multiply by exact float (no lo part): saves 1 FMA.
RESIDUUM_DF_HD df64 mul_f(df64 a, float b) {
  float p, e;
  detail::two_prod(a.hi, b, p, e);
  e = detail::fma_rn(a.lo, b, e);
  float hi, lo;
  detail::quick_two_sum(p, e, hi, lo);
  return {hi, lo};
}

// Division via FP32 quotient + 1 residual refinement step (~47-48 bits, 0 FP64 ops).
RESIDUUM_DF_HD df64 operator/(df64 a, df64 b) {
  float q1 = detail::fdiv_rn(a.hi, b.hi);
  df64 r = a - mul_f(b, q1);
  float q2 = detail::fdiv_rn(r.hi, b.hi);
  float hi, lo;
  detail::quick_two_sum(q1, q2, hi, lo);
  return {hi, lo};
}

RESIDUUM_DF_HD df64 &operator+=(df64 &a, df64 b) { a = a + b; return a; }
RESIDUUM_DF_HD df64 &operator-=(df64 &a, df64 b) { a = a - b; return a; }
RESIDUUM_DF_HD df64 &operator*=(df64 &a, df64 b) { a = a * b; return a; }
RESIDUUM_DF_HD df64 &operator/=(df64 &a, df64 b) { a = a / b; return a; }

// Comparisons are those of the values hi + lo. Several pairs can hold one value (the conversion
// from double cuts hi, arithmetic rounds it), so both sides are brought to hi = RN(hi + lo) first.
namespace detail {
RESIDUUM_DF_HD df64 rounded(df64 a) {
  float s, e;
  quick_two_sum(a.hi, a.lo, s, e);
  return {s, s - s == 0.0f ? e : 0.0f}; // Inf and NaN have no remainder
}
} // namespace detail
RESIDUUM_DF_HD bool operator==(df64 a, df64 b) {
  a = detail::rounded(a), b = detail::rounded(b);
  return a.hi == b.hi && a.lo == b.lo;
}
RESIDUUM_DF_HD bool operator!=(df64 a, df64 b) { return !(a == b); }
RESIDUUM_DF_HD bool operator<(df64 a, df64 b) {
  a = detail::rounded(a), b = detail::rounded(b);
  return a.hi < b.hi || (a.hi == b.hi && a.lo < b.lo);
}
RESIDUUM_DF_HD bool operator<=(df64 a, df64 b) { // not !(b < a), which holds for NaN
  a = detail::rounded(a), b = detail::rounded(b);
  return a.hi < b.hi || (a.hi == b.hi && a.lo <= b.lo);
}
RESIDUUM_DF_HD bool operator>(df64 a, df64 b) { return b < a; }
RESIDUUM_DF_HD bool operator>=(df64 a, df64 b) { return b <= a; }

RESIDUUM_DF_HD df64 fabs(df64 a) { return a.hi < 0.0f ? -a : a; }

// ---------------- Elementary Math (0 FP64 instructions) ----------------

// Reciprocal square root: r = 1/sqrt(a) via FP32 rsqrtf + 1 Newton-Raphson step (~47-48 bits).
RESIDUUM_DF_HD df64 rsqrt(df64 a) {
  float x0 = detail::frsqrt_approx(a.hi);
  // r = x0 + 0.5 * x0 * (1 - a * x0^2)
  df64 x{x0, 0.0f};
  df64 x2 = x * x;
  df64 err = df64{1.0f, 0.0f} - a * x2;
  return x + mul_f(err, 0.5f * x0);
}

// Square root for a > 0. By convention 0 for a <= 0, negative arguments included: no NaN.
RESIDUUM_DF_HD df64 sqrt(df64 a) {
  if (a.hi <= 0.0f)
    return {0.0f, 0.0f};
  float y0 = detail::fdiv_rn(1.0f, detail::frsqrt_approx(a.hi));
  // 1 Newton step: y = y0 + (a - y0^2) / (2 * y0)
  float p, pe;
  detail::two_prod(y0, y0, p, pe);
  df64 rem = a - df64{p, pe};
  float dy = detail::fdiv_rn(rem.hi, 2.0f * y0);
  float hi, lo;
  detail::quick_two_sum(y0, dy, hi, lo);
  return {hi, lo};
}

// Exponential: exp(a) via range reduction a = k * ln(2) + r, |r| <= ln(2)/2,
// degree-11 Horner polynomial in df64, and ldexpf scaling (~47 bits, 0 FP64 ops).
// Range: Inf where the result exceeds the largest float (a > 88.72). 0 for a < -88 by convention,
// although floats go on down to e^-103. Below a = -70 or so lo is subnormal and bits are lost.
RESIDUUM_DF_HD df64 exp(df64 a) {
  // Constants in double-float (exact split of binary64 ln(2) and 1/ln(2))
  // Not constexpr: nvcc -rdc would put them in weak symbols numbered per file, which nvlink merges wrongly.
  constexpr float kInvLn2 = 1.4426950408889634f;
  const df64 kLn2{0.693147182464599609375f, -1.90465429995776804525e-09f};

  if (!(a.hi >= -88.0f)) // also NaN
    return {a.hi < -88.0f ? 0.0f : a.hi, 0.0f};
  if (a.hi > 89.0f)
    return {INFINITY, 0.0f};

  int k = static_cast<int>(std::rintf(a.hi * kInvLn2));
  df64 r = a - mul_f(kLn2, static_cast<float>(k));

  // Degree-11 Taylor polynomial for exp(r) on |r| <= 0.347 (r^7/5040 * 2^-24 < 7e-15).
  // Upper terms (degrees 7..11) only need float precision; degrees 0..6 use df64.
  float rf = r.hi;
  float tail = detail::fma_rn(rf, 1.0f / 39916800.0f, 1.0f / 3628800.0f);
  tail = detail::fma_rn(rf, tail, 1.0f / 362880.0f);
  tail = detail::fma_rn(rf, tail, 1.0f / 40320.0f);
  tail = detail::fma_rn(rf, tail, 1.0f / 5040.0f);

  const df64 c6{1.38888892251998186111e-03f, -3.36310971784049982495e-11f}; // 1/720
  const df64 c5{8.33333376795053482056e-03f, -4.34617201725403294462e-10f}; // 1/120
  const df64 c4{4.16666679084300994873e-02f, -1.24176342100022241975e-09f}; // 1/24
  const df64 c3{1.66666671633720397949e-01f, -4.96705368400088967902e-09f}; // 1/6
  const df64 c2{0.5f, 0.0f};
  const df64 c1{1.0f, 0.0f};

  df64 p = fma(r, df64{tail, 0.0f}, c6);
  p = fma(r, p, c5);
  p = fma(r, p, c4);
  p = fma(r, p, c3);
  p = fma(r, p, c2);
  p = fma(r, p, c1);
  p = fma(r, p, c1);

  const float hi = ldexpf(p.hi, k);
  return {hi, hi == INFINITY ? 0.0f : ldexpf(p.lo, k)};
}

} // namespace residuum
