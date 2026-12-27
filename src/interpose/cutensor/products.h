#pragma once
// What the cuTENSOR part of the interposer needs from the cuBLAS part, which owns the settings,
// the residuum handles and the log.
#include "interpose/cutensor/flatten.h"
#include <cuda_runtime.h>
namespace residuum::interpose {
enum class Outcome { Refused, Done, Failed }; // Refused: nothing was written
bool active(); // switched on, and not a call that residuum makes itself
// owner: the cuTENSOR handle. A and B as the program gave them; alpha, beta on the host.
Outcome multiply(void *owner, cudaStream_t s, const Product &p, const double *alpha, const double *A,
                 const double *B, const double *beta, double *C);
void not_a_product(const char *why); // for the log
void forget(void *owner);
} // namespace residuum::interpose
