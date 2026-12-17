#pragma once
#include <stdint.h>
#ifdef __CUDACC__
#define RESIDUUM_HD __host__ __device__ inline
#else
#define RESIDUUM_HD inline
#endif
