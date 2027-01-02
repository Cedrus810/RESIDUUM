#pragma once
// FP32 C = A op(B) for consumer GPUs: six INT8 products in one kernel where that is faster and
// accurate enough, native cuBLAS SGEMM everywhere else (ADR-0018). Internal prototype, not part of
// the C ABI.
//
// Row-major, alpha = 1, beta = 0, device memory. A is m x k. op 'T': B is n x k, C = A B^T (forward,
// Y = X W^T); op 'N': B is k x n, C = A B (input gradient, dX = G W). C must not overlap A or B.
//
// One handle serves one device and one thread at a time. Its calls may go to several streams, but
// share one workspace and so follow each other. run() and run_prepared() wait for the device once,
// after packing, if the shape is one that the fused kernel is used for; else, and during graph
// capture, they only enqueue the native call. C is written after the decision.
#include "kernels/sm120/fp32/pack.cuh"
#include <cstddef>
#include <cstdint>
namespace residuum::fp32 {
enum class Status { Ok = 0, InvalidValue, AllocFailed, ExecutionFailed, NotSupported };
enum class Path { None = 0, Empty, Fused, Native };
enum class Reason {
  None = 0,
  Arch,      // no SM120
  Shape,     // native is as fast: faster() in gemm_6x8.cuh
  Capture,   // waiting is not possible
  Workspace, // over the limit, or out of memory
  NonFinite, // Inf or NaN in A or B
  Range,     // elements too different in size: accurate() in pack.cuh
  Failed     // the fused call could not be launched
};
struct Info { // of the last call
  Path path;
  Reason reason;          // for Path::Native
  size_t workspace_bytes; // for Path::Fused
};
struct Handle;
struct Prepared;

Status create(Handle **); // for the current device
Status destroy(Handle *); // waits for its calls; prepared matrices must be destroyed before
// Device bytes of the workspace of one call, 0 = no limit.
Status set_workspace_limit(Handle *, size_t bytes);
Info last_call(const Handle *);

Status run(Handle *, cudaStream_t, char op, int64_t m, int64_t n, int64_t k, const float *A, int64_t lda,
           const float *B, int64_t ldb, float *C, int64_t ldc);

// Slices of W, rows x cols, for use as B with the ops in `ops`: "T", "N" or "TN". Each takes
// 3 rows cols bytes and is packed on its own. Waits once. W stays in use, for native calls: it must
// stay allocated and unchanged, and be prepared again after a change. Data that the slices cannot
// hold, a foreign GPU or missing memory are no errors: the calls are then native.
Status prepare(Handle *, cudaStream_t, const char *ops, int64_t rows, int64_t cols, const float *W, int64_t ld, Prepared **);
// op as in run(), B = W; an op that was not asked for packs W in every call. Only with the handle
// that prepared it.
Status run_prepared(Handle *, cudaStream_t, char op, int64_t m, const float *A, int64_t lda, const Prepared *, float *C,
                    int64_t ldc);
size_t prepared_bytes(const Prepared *);
Status destroy(Prepared *); // waits for the calls of its handle
} // namespace residuum::fp32
