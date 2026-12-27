#pragma once
#include "arithmetic/rns/basis.h"
#include "kernels/sm120/int8_gemm/modgemm.h"
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include <functional>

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
  // V0 + 128x128 TN path only: 0 = all moduli in one 3D-grid launch (default),
  // 1 = one modgemm_tn launch per modulus (same kernel, bit-identical R).
  // Diagnostic only: on RTX 5090 launch=1 is slower end-to-end at every size
  // measured (2048/4096/8192: -14% / -14% / -2.6%), see
  // experiments/2026-12-18_batched_diag_fulda/summary.md. Do not use it.
  int launch = 0;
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
  // Operand statistics of the contract path. Separate, because they must
  // survive the ensure() that follows once the planner has chosen a basis.
  void *head = nullptr;
  size_t head_capacity = 0;
  bool frozen = false;           // graph capture: never allocate or free
  std::function<void()> reclaim; // frees idle memory elsewhere before a retry
  M1Workspace() = default;
  M1Workspace(const M1Workspace &) = delete;
  M1Workspace &operator=(const M1Workspace &) = delete;
  ~M1Workspace();
  int ensure(size_t bytes);
  int ensure_head(size_t bytes);
};

// M1 support domain: alpha=1, beta=0, ta=tb=N, column-major, finite binary64,
// device pointers A, B, C. Never writes C if non-finite or uncertifiable.
// If ws != nullptr, reuses persistent device memory (zero cudaMalloc in steady state).
int dgemm_m1(cudaStream_t s, const M1Plan &plan, int64_t m, int64_t n,
             int64_t k, const double *A, int64_t lda, const double *B,
             int64_t ldb, double *C, int64_t ldc, M1Diag *diag = nullptr,
             M1Workspace *ws = nullptr);

} // namespace residuum::blas
