#pragma once
#include <bit>
#include <cstdlib>
#include <fstream>
#include <gmpxx.h>
#include <iostream>
#include <mpfr.h>
#include <random>
#include <vector>
#define CHECK(expr)                                                            \
  do {                                                                         \
    if (!(expr)) {                                                             \
      std::cerr << __FILE__ << ":" << __LINE__ << " failed: " #expr            \
                << std::endl;                                                  \
      std::abort();                                                            \
    }                                                                          \
  } while (0)
inline mpz_class integer(const uint32_t *x, int n, bool neg = false) {
  mpz_class z;
  mpz_import(z.get_mpz_t(), n, -1, 4, 0, 0, x);
  return neg ? -z : z;
}
inline mpq_class scaled(mpq_class x, int e) {
  if (e >= 0)
    x <<= e;
  else
    x >>= -e;
  return x;
}
inline uint64_t rounded(const mpz_class &z, int e) {
  // Keep the complete integer before the single conversion to binary64.
  mpfr_t x;
  mpfr_init2(x, mpz_sizeinbase(z.get_mpz_t(), 2) + 1);
  CHECK(mpfr_set_z_2exp(x, z.get_mpz_t(), e, MPFR_RNDN) == 0);
  auto result = std::bit_cast<uint64_t>(mpfr_get_d(x, MPFR_RNDN));
  mpfr_clear(x);
  return result;
}
