// B-book Task 16: 64-bit index / size arithmetic, checked against __int128
// on shapes whose products exceed 2^31 (no device memory needed).
#include "blas/gemm/layout.h"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
using namespace residuum::blas;
#define CHECK(c)                                                               \
  do {                                                                         \
    if (!(c)) {                                                                \
      std::fprintf(stderr, "%s:%d failed: %s\n", __FILE__, __LINE__, #c);      \
      std::abort();                                                            \
    }                                                                          \
  } while (0)
int main() {
  const int64_t ld = (int64_t(1) << 31) + 8;
  const int64_t js[] = {0, 1, 3, 46340, 46341};
  const int64_t is[] = {0, 1, 7, ld - 1};
  for (int64_t j : js)
    for (int64_t i : is) {
      __int128 want = __int128(i) + __int128(j) * ld;
      CHECK(__int128(cm_offset(i, j, ld)) == want);
    }
  const int64_t m = 46341, n = 46341; // m * n > 2^31
  int64_t mn = 0;
  CHECK(mul_nonneg(m, n, &mn) && __int128(mn) == __int128(m) * n);
  CHECK(mn > INT32_MAX);
  int64_t span = 0;
  CHECK(cm_span(m, n, ld, &span) &&
        __int128(span) == __int128(n - 1) * ld + m);
  CHECK(__int128(cm_offset(m - 1, n - 1, ld)) == __int128(span) - 1);
  // s = 24 planes of 46341 x 46341 int8 residues, still exact in int64.
  int64_t planes = 0;
  CHECK(mul_nonneg(mn, 24, &planes) && __int128(planes) == __int128(mn) * 24);
  // Overflow is reported, never wrapped.
  int64_t out = 0;
  CHECK(!mul_nonneg(int64_t(1) << 32, int64_t(1) << 31, &out));
  CHECK(!cm_span(2, int64_t(1) << 40, int64_t(1) << 24, &out));
  CHECK(!mul_nonneg(-1, 2, &out));
  CHECK(!cm_span(5, 3, 4, &out)); // ld < rows
  std::puts("PASS layout offsets (ld = 2^31+8, m = n = 46341) vs __int128");
  return 0;
}
