#pragma once
/* Accuracy contracts (B-book Task 18). The public form is include/residuum/contract.h.
 *
 * bound_ij is the L10 quantization bound of T = RNE(Z * 2^(a_i + b_j)):
 *   bound_ij = eA_i |B_j|_1 + eB_j |A_i|_1 + K eA_i eB_j.
 * The final rounding (1/2 ulp of T) and the alpha/beta epilogue are separate
 * terms and are not part of the inequalities below. */
#include <cstdint>
namespace residuum {

enum class Accuracy : int32_t {
  /* U1 (relaxed 2026-12-22): bound_ij <= u * (|A||B|)_ij, u = 2^-53. This is
   * K times stricter than the classical gamma_K bound of native DGEMM. It holds
   * trivially when every row and column is exact (bound == 0); otherwise it is
   * proved with a lower bound of |A||B| from one to three extra INT8 planes. */
  NativeCompat = 0,
  /* U3: bound_ij <= atol + rtol * |A_i|_1 * |B_j|_inf. */
  Bounded = 1,
  /* U2: bound_ij <= 1e-14 * |A_i|_inf * |B_j|_inf. This is a norm proxy, not
   * |A||B|: no promise on the relative error of small or cancelled entries. */
  FastFp64 = 2,
  /* No less accurate than native DGEMM, estimated from sampled elements (ErrorSample),
   * not proved. Where the sample cannot tell, NativeCompat takes over. The default of
   * the public interface. */
  NativeLevel = 3,
  /* Internal, for comparisons at equal cost: Contract::moduli moduli, no accuracy target.
   * Zero-sync path requires finite inputs (does not sync to check NaN/Inf). */
  FixedModuli = 4,
};

struct Contract {
  Accuracy accuracy = Accuracy::NativeCompat;
  double atol = 0, rtol = 0;    /* Bounded only; finite, >= 0 */
  uint64_t workspace_limit = 0; /* bytes of library workspace, 0 = no limit */
  /* NativeCompat, internal: the product is a term of a sum (ADR-0017). Its bound stays
   * 2^kPartialError (|A||B|)_ij below u (|A||B|)_ij, which pays for the additions. */
  bool term = false;
  int32_t moduli = 0; /* FixedModuli only */
};
/* For the paths that take no sample: NativeCompat promises more than NativeLevel. */
inline Contract proved(Contract c) {
  if (c.accuracy == Accuracy::NativeLevel)
    c.accuracy = Accuracy::NativeCompat;
  return c;
}

} // namespace residuum
