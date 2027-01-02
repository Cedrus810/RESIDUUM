#pragma once
// Runtime of the DGEMM driver (B-book Task 19): a handle with its native cuBLAS
// handle, plan cache, workspace pool and per-call diagnostics. Internal C++
// interface; the C ABI is Task 21.
//
// Threads: one handle must not be used by two threads at once (as in cuBLAS);
// different handles are independent, also when they use the same prepared operands. One handle may enqueue on several streams:
// a workspace is handed to another stream only after its last call finished.
// Contract::workspace_limit bounds the workspace of one call, not the memory of
// the process.
#include "blas/batched/dgemm_batched.h"
#include "blas/gemm/dgemm.h"
namespace residuum::runtime {
struct Handle;
enum class Role { A = 0, B = 1 };

struct Options {
  // FixedPlan, see blas::DgemmPlan::fixed. With allow_native the native product is
  // computed on every call; without it a failed proof leaves C unchanged and
  // Diagnostics::proved is 0.
  const dispatch::KernelPlan *fixed = nullptr;
  bool allow_native = true;
  const Prepared *a = nullptr, *b = nullptr; // replace A, lda / B, ldb
  int64_t panel_k = 0, scaled_k = 0; // see blas::DgemmPlan
  const double *alpha_at = nullptr, *beta_at = nullptr; // see blas::DgemmPlan
};
struct Diagnostics {
  blas::DgemmPath path;
  dispatch::KernelPlan plan; // scheme and fallback_reason included
  int proved;    // 1 = the contract was proved
  int estimated; // 1 = NativeLevel by its sample. Neither: native result, or C unchanged
  size_t workspace_bytes, head_bytes; // see DgemmDiag
  float ms[int(Stage::Count)];
};

// How much of the GPU one call may take at a time (design v0.1, section 9.3). Only the blocks
// change, never the result. Balanced: no Strassen, C in blocks of at most 8192 x 8192.
// Background: at most 4096 x 4096 x 16384, so that other programs get the GPU between short
// kernels. There is no stream priority below the default one to go with it. Calls with a fixed
// plan or prepared operands, batches, the 2M complex product and native fallbacks do not follow.
enum class Budget { Performance = 0, Balanced = 1, Background = 2 };
int set_budget(Handle *, Budget);

int create(Handle **); // for the current device; returns M1Status like the rest
// Waits for the calls of this handle, then frees everything it owns.
int destroy(Handle *);

int dgemm(Handle *, cudaStream_t, const Contract &, char transa, char transb, int64_t m,
          int64_t n, int64_t k, double alpha, const double *A, int64_t lda,
          const double *B, int64_t ldb, double beta, double *C, int64_t ldc,
          const Options &opt = {});
int dgemm_batched(Handle *, cudaStream_t, const Contract &, const blas::BatchedArgs &,
                  bool allow_native = true);
// D = alpha op(A) op(B) + beta C for interleaved complex matrices, op in {'N', 'T', 'C'}; ld in
// complex elements, scalars {re, im}. Computed as one real 2m x n x 2k product (ADR-0014), so
// the plan reported afterwards is that of the real product. No FixedPlan, prepared operands
// or graph capture. bad_arg as for dgemm.
struct ComplexArgs {
  char transa, transb;
  int64_t m, n, k;
  double alpha[2];
  const double *A;
  int64_t lda;
  const double *B;
  int64_t ldb;
  double beta[2];
  double *C;
  int64_t ldc;
  bool four_products = false; // never the 2M method (ADR-0015); for tests and measurements
};
int zgemm(Handle *, cudaStream_t, const Contract &, const ComplexArgs &, bool allow_native = true);
// Turns on the SmallProblem rule with a data file of tools/autotune, or off (path
// null). NotSupported if the file belongs to another GPU model or library version;
// the rule is off after any failure.
int load_tuning(Handle *, const char *path);
// Plan of the last call. Host data, never waits.
int plan_info(const Handle *, dispatch::KernelPlan *);
// The last call failed before it got here: nothing of the one before may be reported for it.
void forget_call(Handle *);
// Everything the driver reported about the last call.
const blas::DgemmDiag &last_call(const Handle *);
// Waits for the last call only, not for the device or the stream. Not available
// for a call that was captured into a graph.
int diagnostics(Handle *, Diagnostics *);

// Memory for one FixedPlan call that will be captured into a graph; the graph then
// owns it until destroy(). Call it once per captured dgemm, before the capture.
int reserve(Handle *, const dispatch::KernelPlan &, const dispatch::ProblemDesc &,
            bool allow_native);

// Scans and encodes op(X) (count x k for role A, k x count for role B). Waits for
// the stream once. s, q: planes and bits per element; 0 = what the contract needs
// if the other operand has similar statistics. X must stay valid and unchanged.
int prepare(Handle *, cudaStream_t, const Contract &, Role, char trans, int64_t count,
            int64_t k, const double *X, int64_t ld, Prepared **out, int s = 0, int q = 0);
// Rescans X and compares the statistics. A debugging aid: equal statistics do not
// prove equal data.
int prepared_validate(Handle *, cudaStream_t, const Prepared *, bool *unchanged);
// Waits for the last use on every stream, then frees the object. No call may still be about to
// use it.
int release(Prepared *);
} // namespace residuum::runtime
