#include "sgemm.h"
#include "kernels/sm120/fp32/gemm_6x8.cuh"
#include <cublas_v2.h>
#include <new>
namespace residuum::fp32 {
using namespace residuum::sm120::fp32;
struct Handle {
  int device = 0, major = 0;
  cublasHandle_t blas = nullptr;
  void *memory = nullptr; // workspace
  size_t capacity = 0, limit = 0;
  cudaEvent_t done = nullptr; // of the last call that uses it, or a prepared matrix
  Spread *seen = nullptr;     // pinned
  Info info{};
};
struct Prepared {
  struct Side {
    bool asked = false; // else the op packs W in every call
    void *memory = nullptr;
    Sliced x{};
    Spread spread{};
    Reason reason = Reason::None; // why it cannot be used
  };
  Handle *owner;
  int64_t rows, cols, ld;
  const float *W;
  Side t, n; // op 'T': vectors are the rows of W; op 'N': the columns
  size_t bytes = 0;
};
namespace {
size_t align(size_t x) { return (x + 255) & ~size_t(255); }
bool capturing(cudaStream_t s) {
  cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
  return cudaStreamIsCapturing(s, &st) || st != cudaStreamCaptureStatusNone;
}
bool here(const Handle *h) {
  int device = -1;
  return h && !cudaGetDevice(&device) && device == h->device;
}
// Hands out pieces of the workspace; with base = nullptr it only counts.
struct Slices {
  uint8_t *base = nullptr;
  size_t used = 0;
  template <class T> T *take(size_t n) {
    T *p = reinterpret_cast<T *>(base + used);
    used += align(n * sizeof(T));
    return p;
  }
  Sliced take_sliced(int count, int k) {
    const int64_t pitch = pitch_of(k);
    auto *planes = take<int8_t>(size_t(3 * count) * size_t(pitch));
    return {planes, take<int32_t>(size_t(count)), count, k, pitch};
  }
};
// The calls before are done with the old memory when it goes.
bool ensure(Handle *h, size_t bytes) {
  if (h->limit && bytes > h->limit)
    return false;
  if (bytes <= h->capacity)
    return true;
  if (cudaEventSynchronize(h->done))
    return false;
  cudaFree(h->memory);
  h->memory = nullptr, h->capacity = 0;
  if (cudaMalloc(&h->memory, bytes))
    return false;
  h->capacity = bytes;
  return true;
}
Status native(Handle *h, cudaStream_t s, char op, int64_t m, int64_t n, int64_t k, const float *A, int64_t lda,
              const float *B, int64_t ldb, float *C, int64_t ldc, Reason why) {
  h->info = {Path::Native, why, 0};
  const float one = 1, zero = 0;
  // Row-major is the transposed problem: C^T = op(B)^T A^T.
  const bool ok = !cublasSetStream(h->blas, s) &&
                  !cublasSgemm_64(h->blas, op == 'T' ? CUBLAS_OP_T : CUBLAS_OP_N, CUBLAS_OP_N, n, m, k, &one, B, ldb, A,
                                  lda, &zero, C, ldc);
  if (!ok)
    h->info = {};
  return ok ? Status::Ok : Status::ExecutionFailed;
}
Reason unusable(const Spread &x) { return x.nonfinite ? Reason::NonFinite : Reason::Range; }

// side: the prepared op(B), or null.
Status multiply(Handle *h, cudaStream_t s, char op, int64_t m, int64_t n, int64_t k, const float *A, int64_t lda,
                const float *B, int64_t ldb, const Prepared::Side *side, float *C, int64_t ldc) {
  h->info = {};
  if (m < 0 || n < 0 || k < 0 || lda < (k > 1 ? k : 1) || ldb < (op == 'T' ? (k > 1 ? k : 1) : (n > 1 ? n : 1)) ||
      ldc < (n > 1 ? n : 1))
    return Status::InvalidValue;
  if (!m || !n) {
    h->info.path = Path::Empty;
    return Status::Ok;
  }
  if (!C || (k && (!A || !B)))
    return Status::InvalidValue;
  if (!k) {
    if (cudaMemset2DAsync(C, size_t(ldc) * 4, 0, size_t(n) * 4, size_t(m), s))
      return Status::ExecutionFailed;
    h->info.path = Path::Empty;
    return Status::Ok;
  }
  auto fallback = [&](Reason why) { return native(h, s, op, m, n, k, A, lda, B, ldb, C, ldc, why); };
  if (h->major != 12)
    return fallback(Reason::Arch);
  if (m > INT32_MAX || n > INT32_MAX || k > INT32_MAX || !faster(int(m), int(n), int(k)))
    return fallback(Reason::Shape);
  if (capturing(s))
    return fallback(Reason::Capture);
  if (side && side->reason != Reason::None)
    return fallback(side->reason);
  Sliced a, b;
  Vector *scratch;
  Spread *spread;
  int64_t *sum;
  auto layout = [&](uint8_t *base) {
    Slices w{base};
    a = w.take_sliced(int(m), int(k));
    b = side ? side->x : w.take_sliced(int(n), int(k));
    scratch = w.take<Vector>(size_t(m > n ? m : n));
    spread = w.take<Spread>(2);
    sum = w.take<int64_t>(sum_bytes(int(m), int(n), int(k)) / 8);
    return w.used;
  };
  const size_t bytes = layout(nullptr);
  if (!ensure(h, bytes))
    return fallback(Reason::Workspace);
  layout(static_cast<uint8_t *>(h->memory));
  // Everything up to the decision only touches the workspace. After a failure on the way the
  // native call decides whether the stream still works.
  const bool packed = !cudaStreamWaitEvent(s, h->done) && !pack(s, true, A, lda, a, spread, scratch) &&
                      (side || !pack(s, op == 'T', B, ldb, b, spread + 1, scratch)) &&
                      !cudaMemcpyAsync(h->seen, spread, (side ? 1 : 2) * sizeof(Spread), cudaMemcpyDeviceToHost, s);
  const bool waited = !cudaStreamSynchronize(s);
  if (!packed || !waited)
    return fallback(Reason::Failed);
  const Spread &sa = h->seen[0], &sb = side ? side->spread : h->seen[1];
  if (!accurate(sa, sb, int(k)))
    return fallback(sa.nonfinite || sb.nonfinite ? Reason::NonFinite : Reason::Range);
  const int rc = gemm(s, a, b, C, ldc, sum);
  if (cudaEventRecord(h->done, s))
    return Status::ExecutionFailed;
  if (rc) // beta = 0: whatever is in C is overwritten
    return fallback(Reason::Failed);
  h->info = {Path::Fused, Reason::None, bytes};
  return Status::Ok;
}
// Slices of W for one op. Without them side->reason says why.
Status fill(Handle *h, cudaStream_t s, const Prepared &p, bool rows, Prepared::Side *side) {
  const int64_t count = rows ? p.rows : p.cols, k = rows ? p.cols : p.rows;
  auto without = [&](Reason why) {
    cudaFree(side->memory);
    side->memory = nullptr;
    side->reason = why;
    return Status::Ok;
  };
  if (h->major != 12)
    return without(Reason::Arch);
  if (count > INT32_MAX || k > INT32_MAX || count < 1 || k < 1)
    return without(Reason::Shape);
  Slices size, own;
  size.take_sliced(int(count), int(k));
  auto scratch_of = [&](uint8_t *base, Vector **v, Spread **x) {
    Slices w{base};
    *v = w.take<Vector>(size_t(count)), *x = w.take<Spread>(1);
    return w.used;
  };
  Vector *scratch;
  Spread *spread;
  if (!ensure(h, scratch_of(nullptr, &scratch, &spread)) || cudaMalloc(&side->memory, size.used))
    return without(Reason::Workspace);
  scratch_of(static_cast<uint8_t *>(h->memory), &scratch, &spread);
  own.base = static_cast<uint8_t *>(side->memory);
  side->x = own.take_sliced(int(count), int(k));
  if (cudaStreamWaitEvent(s, h->done) || pack(s, rows, p.W, p.ld, side->x, spread, scratch) ||
      cudaMemcpyAsync(h->seen, spread, sizeof(Spread), cudaMemcpyDeviceToHost, s) || cudaStreamSynchronize(s)) {
    cudaStreamSynchronize(s);
    without(Reason::Failed);
    return Status::ExecutionFailed;
  }
  side->spread = h->seen[0];
  // The least that any A can add: every element of a row of the same size.
  const Spread flat{1 << 16, 1 << 16, 1, 0};
  return accurate(flat, side->spread, int(k)) ? Status::Ok : without(unusable(side->spread));
}
} // namespace

Status create(Handle **out) {
  if (!out)
    return Status::InvalidValue;
  *out = nullptr;
  auto *h = new (std::nothrow) Handle;
  if (!h)
    return Status::AllocFailed;
  if (cudaGetDevice(&h->device) || cudaDeviceGetAttribute(&h->major, cudaDevAttrComputeCapabilityMajor, h->device) ||
      cublasCreate(&h->blas) || cublasSetMathMode(h->blas, CUBLAS_DEFAULT_MATH) || // no TF32
      cudaEventCreateWithFlags(&h->done, cudaEventDisableTiming) || cudaMallocHost(&h->seen, 2 * sizeof(Spread))) {
    destroy(h);
    return Status::ExecutionFailed;
  }
  *out = h;
  return Status::Ok;
}
Status destroy(Handle *h) {
  if (!h)
    return Status::Ok;
  bool ok = !h->done || !cudaEventSynchronize(h->done);
  ok = (!h->blas || !cublasDestroy(h->blas)) && ok;
  ok = !cudaFree(h->memory) && ok;
  ok = !cudaFreeHost(h->seen) && ok;
  ok = (!h->done || !cudaEventDestroy(h->done)) && ok;
  delete h;
  return ok ? Status::Ok : Status::ExecutionFailed;
}
Status set_workspace_limit(Handle *h, size_t bytes) {
  if (!h)
    return Status::InvalidValue;
  h->limit = bytes;
  return Status::Ok;
}
Info last_call(const Handle *h) { return h ? h->info : Info{}; }

Status run(Handle *h, cudaStream_t s, char op, int64_t m, int64_t n, int64_t k, const float *A, int64_t lda, const float *B,
           int64_t ldb, float *C, int64_t ldc) {
  if (!here(h) || (op != 'T' && op != 'N')) {
    if (h)
      h->info = {};
    return Status::InvalidValue;
  }
  return multiply(h, s, op, m, n, k, A, lda, B, ldb, nullptr, C, ldc);
}
Status prepare(Handle *h, cudaStream_t s, const char *ops, int64_t rows, int64_t cols, const float *W, int64_t ld,
               Prepared **out) {
  if (!out)
    return Status::InvalidValue;
  *out = nullptr;
  bool t = false, n = false, known = ops && *ops;
  for (const char *o = ops; o && *o; ++o)
    t |= *o == 'T', n |= *o == 'N', known &= *o == 'T' || *o == 'N';
  if (!here(h) || !known || rows < 0 || cols < 0 || ld < (cols > 1 ? cols : 1) || (rows && cols && !W))
    return Status::InvalidValue;
  if (capturing(s))
    return Status::NotSupported;
  auto *p = new (std::nothrow) Prepared{h, rows, cols, ld, W, {}, {}, 0};
  if (!p)
    return Status::AllocFailed;
  p->t.asked = t, p->n.asked = n;
  if ((t && fill(h, s, *p, true, &p->t) != Status::Ok) || (n && fill(h, s, *p, false, &p->n) != Status::Ok)) {
    destroy(p);
    return Status::ExecutionFailed;
  }
  for (const auto *side : {&p->t, &p->n})
    if (side->memory)
      p->bytes += size_t(3 * side->x.plane()) + size_t(side->x.count) * 4;
  *out = p;
  return Status::Ok;
}
Status run_prepared(Handle *h, cudaStream_t s, char op, int64_t m, const float *A, int64_t lda, const Prepared *p, float *C,
                    int64_t ldc) {
  if (!here(h) || !p || p->owner != h || (op != 'T' && op != 'N')) {
    if (h)
      h->info = {};
    return Status::InvalidValue;
  }
  const bool t = op == 'T';
  const Prepared::Side &side = t ? p->t : p->n;
  return multiply(h, s, op, m, t ? p->rows : p->cols, t ? p->cols : p->rows, A, lda, p->W, p->ld,
                  side.asked ? &side : nullptr, C, ldc);
}
size_t prepared_bytes(const Prepared *p) { return p ? p->bytes : 0; }
Status destroy(Prepared *p) {
  if (!p)
    return Status::Ok;
  bool ok = !cudaEventSynchronize(p->owner->done);
  ok = !cudaFree(p->t.memory) && ok;
  ok = !cudaFree(p->n.memory) && ok;
  delete p;
  return ok ? Status::Ok : Status::ExecutionFailed;
}
} // namespace residuum::fp32
