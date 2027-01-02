#pragma once
// M2 DGEMM driver (B-book Task 16 + 17): D = alpha * op(A) * op(B) + beta * C,
// column-major, op in {N, T, C} (C == T for real data), 64-bit shapes.
// Transposes are absorbed in scan/encode: the encoded planes have the same
// physical (K-major) layout as M1, so the modular GEMM / CRT kernels never see
// op(). Internal C++ interface; the public C ABI is Task 21.
#include "blas/gemm/dgemm_m1.h"
#include "dispatcher/planner/planner.h"
#include "dispatcher/planner/tuning.h"
#include "kernels/native/cublas_native.h"
#include "runtime/prepared.h"
#include "runtime/trace.h"

namespace residuum::blas {

// The call is the real form of a complex product (blas/complex/expand.h): m and k are twice
// the complex ones, the operands are given here, and A, B of dgemm() are the same pointers with
// leading dimensions in doubles. The scan and the 2M method (ADR-0015) read them as they are;
// the real form is written only when a lower bound or the 4M method needs it.
struct ComplexSource {
  char transa, transb; // 'N', 'T', 'C'
  const double *A;
  int64_t lda; // complex elements
  const double *B;
  int64_t ldb;
  M1Workspace *real_form;     // memory for it
  bool four_products = false; // never 2M
};

struct DgemmPlan {
  M1Variant variant = M1Variant::V0; // V0 (TN batched + CRT pack) or V1 fused
  int s = 16;                        // RNS basis size (2..24)
  int qa = 0, qb = 0;                // <= 0: L3 plan_bits for this K
  // Contract mode (Task 18 / 19 SyncPlan): when set, s, qa, qb are ignored.
  // The operands are scanned and the planner picks the smallest basis that
  // proves the contract and M/N blocks that fit the workspace. If the device
  // is out of memory, smaller blocks are tried. When no emulated plan exists
  // (DgemmDiag::kernel_plan.fallback_reason), `native` runs the whole call; if
  // it is null, NonFinite / PlanRejected is returned. The decision always
  // precedes the first write to C.
  const Contract *contract = nullptr;
  dispatch::PlanCache *cache = nullptr; // optional, contract mode only
  NativeBlas *native = nullptr;         // optional, contract mode only
  // Optional: calls that native is expected to finish earlier go there at once. No
  // effect without `native`, with a FixedPlan, a prepared operand or panel_k. It also limits
  // the number of panels of scaled_k = 0.
  const dispatch::Tuning *tuning = nullptr;
  // One Strassen level, same bits: -1 = planner's choice (fixed basis: off),
  // 0 = off, 1 = on where it applies (V0, no outlier split, workspace).
  int strassen = -1;
  // > 0: encode K in panels of this size (a multiple of 128, V0), same bits.
  int64_t panel_k = 0;
  // Where one scale per row and column of the operands cannot prove the contract: K panels
  // with scales of their own (ADR-0017), halved where that is still not enough. -1 = never.
  // > 0: panels of just this length, a multiple of 128, wherever they prove the contract.
  int64_t scaled_k = 0;
  // > 0: C in blocks of at most this many rows and columns, and no Strassen; K in panels of at
  // most most_k (a multiple of 128). Same plan, same bits, less memory, shorter kernels. The 2M
  // product and prepared operands stay in one piece.
  int64_t most_block = 0, most_k = 0;
  // FixedPlan (contract mode): run this plan without any host synchronization.
  // The device proves the contract for the actual data; the result goes to a
  // staging buffer and one kernel commits it. On failure the result of `native`
  // is committed, which therefore runs EVERY time; without `native`, C is left
  // unchanged and only *fixed_status tells. Allowed in graph capture if ws
  // already has the memory (fixed_workspace).
  const dispatch::KernelPlan *fixed = nullptr;
  // Pinned host int, written in stream order: 1 = proved, 2 = estimated (NativeLevel), 0 = neither.
  int *fixed_status = nullptr;
  // FixedPlan only: alpha and beta in device memory, read when the call executes.
  // The arguments alpha and beta are then ignored, and alpha == 0 is no shortcut:
  // A and B are read, D = fma(0, T, beta * C).
  const double *alpha_at = nullptr, *beta_at = nullptr;
  // Operands encoded beforehand; A / lda or B / ldb are then taken from them. If
  // the contract cannot be proved with their bits, the call runs without them, still under
  // the contract of prepared calls: NativeLevel means NativeCompat.
  const runtime::Prepared *prep_a = nullptr, *prep_b = nullptr;
  // Optional: lower bounds of |A||B| found for pairs of prepared operands, by generation.
  dispatch::BoundCache *bounds = nullptr;
  const ComplexSource *complex = nullptr; // contract mode only
  // Records stage events here instead of waiting for them in the call.
  runtime::CallTrace *trace = nullptr;
};

enum class DgemmPath : int {
  None = 0,
  QuickReturn = 1, // m == 0 || n == 0 || ((alpha == 0 || k == 0) && beta == 1)
  BetaOnly = 2,    // alpha == 0 || k == 0: C = beta * C (beta == 0 -> +0)
  Emulated = 3,    // scan -> certify -> encode -> modular GEMM -> CRT + epilogue
  Native = 4,      // contract mode fallback (Path C)
  Fixed = 5,       // FixedPlan: which result was committed is decided on the device
};

struct DgemmDiag {
  M1Diag stages;    // valid for DgemmPath::Emulated
  DgemmPath path = DgemmPath::None;
  int bad_arg = 0;  // 1-based reference-BLAS argument position on InvalidValue
  dispatch::KernelPlan kernel_plan{}; // contract mode only
  dispatch::ProblemStats stats{};     // contract mode only
  float product_ms = 0; // |A||B| lower bound, 0 if it was not needed
  bool estimated = false; // NativeLevel by its sample: not proved. FixedPlan: see fixed_status
  size_t head_bytes = 0;  // statistics (M1Workspace::head), not part of stages.workspace_bytes
  size_t real_form_bytes = 0; // ComplexSource: operands written out as real matrices
};

// Argument positions follow reference DGEMM / xerbla:
// 1 transa, 2 transb, 3 m, 4 n, 5 k, 6 alpha, 7 A, 8 lda, 9 B, 10 ldb,
// 11 beta, 12 C, 13 ldc.
// Returns M1Status. C is never written unless the result is Ok. With
// DgemmPath::Emulated the host synchronizes once after scan (certification;
// workspace_limit covers M1Workspace::ptr, not the small statistics buffer);
// the remaining kernels are only enqueued on stream `s` unless diag != nullptr
// without plan.trace (the call then waits for its stage times) or ws == nullptr
// (the temporary workspace is freed before returning, which synchronizes).
// No element of C may belong to A or B (undefined, as in reference BLAS; not checked). Blocks
// of one matrix are fine although their address ranges interleave, as in blocked LU.
int dgemm(cudaStream_t s, const DgemmPlan &plan, char transa, char transb,
          int64_t m, int64_t n, int64_t k, double alpha, const double *A,
          int64_t lda, const double *B, int64_t ldb, double beta, double *C,
          int64_t ldc, DgemmDiag *diag = nullptr, M1Workspace *ws = nullptr);

// Device bytes a FixedPlan call needs in M1Workspace::head and ::ptr. False if the
// plan does not fit the problem.
bool fixed_workspace(const dispatch::KernelPlan &, const dispatch::ProblemDesc &,
                     bool native, size_t *head, size_t *body);

// C = beta * C on an m x n column-major view (beta == 0 writes +0 without
// reading C; beta == 1 is a no-op). Used for alpha == 0 / k == 0.
int scale_c(cudaStream_t s, int64_t m, int64_t n, double beta, double *C,
            int64_t ldc);

} // namespace residuum::blas
