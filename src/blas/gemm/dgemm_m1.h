#pragma once
#include "arithmetic/rns/basis.h"
#include "kernels/sm120/int8_gemm/modgemm.h"
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

namespace residuum::blas {

enum class M1Variant { V0, V1, V2 };

enum class M1Status : int {
  Ok = 0,
  InvalidValue = 1,
  NonFinite = 2,
  PlanRejected = 3,
  AllocFailed = 4,
  ExecutionFailed = 5,
  NotSupported = 6,
};

struct M1Plan {
  M1Variant variant;
  int s;
  sm120::ModGemmConfig cfg;
  int qa; // <= 0 means auto via L3 plan_bits
  int qb; // <= 0 means auto via L3 plan_bits
};

struct M1Diag {
  float scan_ms = 0;
  float sync_ms = 0;
  float encode_ms = 0;
  float modgemm_ms = 0;
  float crt_pack_ms = 0;
  float total_ms = 0;
  size_t workspace_bytes = 0;
  int qa = 0, qb = 0;
  int u_bits = 0, v_bits = 0;
  int chunk[basis::kMaxModuli]{};
};

struct M1Workspace {
  void *ptr = nullptr;
  size_t capacity = 0;
  ~M1Workspace();
  int ensure(size_t bytes);
};

// M1 support domain: alpha=1, beta=0, ta=tb=N, column-major, finite binary64,
// device pointers A, B, C. Never writes C if non-finite or uncertifiable.
// If ws != nullptr, reuses persistent device memory (zero cudaMalloc in steady state).
int dgemm_m1(cudaStream_t s, const M1Plan &plan, int64_t m, int64_t n,
             int64_t k, const double *A, int64_t lda, const double *B,
             int64_t ldb, double *C, int64_t ldc, M1Diag *diag = nullptr,
             M1Workspace *ws = nullptr);

} // namespace residuum::blas
