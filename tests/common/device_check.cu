#include "arithmetic/crt/crt_e.h"
#include "arithmetic/quantize/quantize.h"
#include "arithmetic/rns/residue.h"
using namespace residuum::arith;
__global__ void check(const residuum::basis::Table *t, uint64_t bits,
                      uint32_t *r, uint64_t *result) {
  if (classify(bits) >= FpClass::Inf)
    return;
  VecStats stats{};
  stats_accumulate(stats, bits);
  bool exact;
  int a = scale_exponent(stats, 60, &exact);
  uint32_t x[5]{};
  bool neg = quantize_one(bits, a, x, 5);
  int v = residue_centered(x, 5, neg, 255);
  r[0] = addmod(r[0], reduce_acc(v, 255), 255);
  neg = reconstruct<5>(*t, r, x);
  *result = pack_rne(x, 5, neg, a);
}
