#ifndef RESIDUUM_CONTRACT_H
#define RESIDUUM_CONTRACT_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

/* How accurate the product is. bound_ij is the proved error of one element before
 * the final rounding to binary64 (half an ulp) and the alpha/beta operations, both
 * of which come on top. u = 2^-53, |A||B| elementwise. */
typedef enum {
  /* bound_ij <= u (|A||B|)_ij. About K times stricter than the classical bound of
   * a native DGEMM. The default. */
  RESIDUUM_ACCURACY_NATIVE_COMPAT = 0,
  /* bound_ij <= atol + rtol |A_i|_1 |B_j|_inf. */
  RESIDUUM_ACCURACY_BOUNDED = 1,
  /* bound_ij <= 1e-14 |A_i|_inf |B_j|_inf. A norm bound: small elements may have few
   * correct digits when the data span many orders of magnitude. */
  RESIDUUM_ACCURACY_FAST_FP64 = 2
} residuum_accuracy;

/* Inputs with Inf or NaN. */
typedef enum { RESIDUUM_SPECIALS_NATIVE = 0 /* computed by native DGEMM */ } residuum_specials;

/* Fill with RESIDUUM_CONTRACT_INIT, then change fields. Versioning: struct_size is
 * the sizeof the caller was compiled with. Fields the caller does not have get their
 * default; a longer struct is accepted if the part unknown to the library is zero. */
typedef struct {
  size_t struct_size;
  int accuracy;        /* residuum_accuracy */
  double atol, rtol;   /* BOUNDED only; finite, >= 0 */
  int deterministic;   /* accepted for clarity: results never depend on timing or on
                          earlier calls, whatever this says */
  int specials;        /* residuum_specials */
  size_t workspace_limit;    /* device bytes of one call, 0 = no limit */
  int allow_native_fallback; /* 1: native DGEMM when nothing faster can be proved.
                                0: RESIDUUM_STATUS_CONTRACT_UNSATISFIABLE instead */
} residuum_contract;
#define RESIDUUM_CONTRACT_INIT                                                 \
  { sizeof(residuum_contract), RESIDUUM_ACCURACY_NATIVE_COMPAT, 0.0, 0.0, 1,   \
    RESIDUUM_SPECIALS_NATIVE, 0, 1 }

#ifdef __cplusplus
}
#endif
#endif
