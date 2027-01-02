// libresiduum_interpose.so: LD_PRELOAD for programs that multiply binary64 matrices
// with cuBLAS (B-book Task 24, docs/interpose.md). Does nothing unless RESIDUUM_INTERPOSE=1.
//
// Rules: the caller's handle is only read; whatever is not understood goes to cuBLAS, and
// so does every call that residuum refuses, which happens before C is written.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include "dispatcher/planner/tuning.h"
#include "interpose/cutensor/products.h"
#include <dlfcn.h>
#include <memory>
#include <mutex>
#include <vector>
#include <residuum/blas.h>
#include <string>
#include <unordered_map>
namespace {
// Int is int, or int64_t in the _64 functions.
using Stride = long long;
template <class Int>
using Dgemm = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, cublasOperation_t, Int, Int, Int,
                                 const double *, const double *, Int, const double *, Int,
                                 const double *, double *, Int);
template <class Int>
using Zgemm = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, cublasOperation_t, Int, Int, Int,
                                 const cuDoubleComplex *, const cuDoubleComplex *, Int,
                                 const cuDoubleComplex *, Int, const cuDoubleComplex *,
                                 cuDoubleComplex *, Int);
template <class Int>
using GemmEx = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, cublasOperation_t, Int, Int,
                                  Int, const void *, const void *, cudaDataType, Int, const void *,
                                  cudaDataType, Int, const void *, void *, cudaDataType, Int,
                                  cublasComputeType_t, cublasGemmAlgo_t);
template <class Int>
using DgemmBatch = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, cublasOperation_t, Int, Int,
                                      Int, const double *, const double *, Int, Stride,
                                      const double *, Int, Stride, const double *, double *, Int,
                                      Stride, Int);
template <class Int>
using GemmBatchEx = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, cublasOperation_t, Int,
                                       Int, Int, const void *, const void *, cudaDataType, Int,
                                       Stride, const void *, cudaDataType, Int, Stride, const void *,
                                       void *, cudaDataType, Int, Stride, Int, cublasComputeType_t,
                                       cublasGemmAlgo_t);
using Destroy = cublasStatus_t (*)(cublasHandle_t);
// Only the soname version whose headers this file was compiled with: the handle of another
// cuBLAS must never reach these functions.
template <class F> F real(const char *name) {
  if (void *f = dlvsym(RTLD_NEXT, name, "libcublas.so.13"))
    return reinterpret_cast<F>(f);
  fprintf(stderr, "residuum_interpose: %s not found: %s\n", name, dlerror());
  abort(); // the program would have failed to start without the preload
}
bool flag(const char *name) {
  const char *v = getenv(name);
  return v && *v && strcmp(v, "0");
}

struct ShapeKey {
  int64_t mb, nb, kb, batch;
  uint8_t ta, tb, complex, tensor;
  bool operator==(const ShapeKey &) const = default;
};
struct ShapeKeyHash {
  size_t operator()(const ShapeKey &k) const noexcept {
    auto mix = [](uint64_t x) {
      x ^= x >> 33;
      x *= 0xff51afd7ed558ccdull;
      x ^= x >> 33;
      x *= 0xc4ceb9fe1a85ec53ull;
      return x ^ (x >> 33);
    };
    uint64_t h = mix(uint64_t(k.mb));
    h ^= mix(uint64_t(k.nb) + 0x9e3779b97f4a7c15ull);
    h ^= mix(uint64_t(k.kb) + 0xbf58476d1ce4e5b9ull);
    h ^= mix(uint64_t(k.batch) + 0x94d049bb133111ebull);
    h ^= mix((uint64_t(k.ta) << 24) | (uint64_t(k.tb) << 16) | (uint64_t(k.complex) << 8) | k.tensor);
    return size_t(h);
  }
};
struct ShapeGate {
  int fails = 0;     // consecutive "not provable" failures on this shape bucket
  int skip_left = 0; // remaining calls to pass straight to cuBLAS/cuTENSOR
  int cooldown = 0;  // current skip window (8 -> 16 -> 32 -> 64)
};
struct Entry {
  std::mutex busy; // cuBLAS lets threads share a handle, residuum does not
  residuum_handle h = nullptr;
  ~Entry() {
    if (h)
      residuum_destroy(h);
  }
};
struct State {
  const bool on = [] {
    const char *v = getenv("RESIDUUM_INTERPOSE");
    return v && !strcmp(v, "1");
  }();
  // cuBLAS emulates by itself then, whatever the math mode of the handle says.
  const bool emulating = flag("CUBLAS_EMULATE_DOUBLE_PRECISION");
  // For tests: residuum proves the contract, then refuses for lack of memory.
  const bool refuse = flag("RESIDUUM_INTERPOSE_REFUSE");
  // Log the stage times as well, for which every call is waited for.
  const bool times = flag("RESIDUUM_INTERPOSE_TIMES");
  // Skip repeated proof attempts on shapes that keep failing certification (default on).
  const bool circuit = [] {
    const char *v = getenv("RESIDUUM_INTERPOSE_CIRCUIT");
    return !(v && !strcmp(v, "0"));
  }();
  const char *const tuning = getenv("RESIDUUM_TUNING");
  const char *const limit = getenv("RESIDUUM_WORKSPACE_MB");
  FILE *const log = [] {
    const char *path = getenv("RESIDUUM_INTERPOSE_LOG");
    FILE *f = path && *path ? fopen(path, "a") : nullptr;
    if (f)
      setvbuf(f, nullptr, _IOLBF, 1 << 12); // a line is one write
    return f;
  }();
  // Operands of real programs for benchmarks/gemm/check_saved.cu: a directory, which calls
  // (every n-th, default all) and how much altogether, without which nothing is saved.
  const char *const save = getenv("RESIDUUM_INTERPOSE_SAVE");
  const long long save_every = [] {
    const char *v = getenv("RESIDUUM_INTERPOSE_SAVE_EVERY");
    return v && atoll(v) > 0 ? atoll(v) : 1;
  }();
  double save_left = [] { // bytes
    const char *v = getenv("RESIDUUM_INTERPOSE_SAVE_GB");
    return v ? atof(v) * 1e9 : 0;
  }();
  long long seen = 0;
  std::mutex save_lock;
  std::mutex gate_lock;
  std::unordered_map<ShapeKey, ShapeGate, ShapeKeyHash> gates;
  std::mutex lock;
  std::unordered_map<cublasHandle_t, std::shared_ptr<Entry>> map;
};
// Never destroyed: other libraries may call cuBLAS while the process exits.
State &state() {
  static State *s = new State;
  return *s;
}
// Set while residuum runs: its own cuBLAS calls arrive here as well.
thread_local bool inside = false;
struct Inside {
  Inside() { inside = true; }
  ~Inside() { inside = false; }
};

// tensor: for contractions. What residuum cannot prove then goes back to cuTENSOR, and the
// workspace is small, because these programs fill the GPU with their tensors.
residuum_handle open_handle(bool tensor) {
  State &g = state();
  int device;
  residuum_handle h = nullptr;
  if (cudaGetDevice(&device) || residuum_create(&h, device) != RESIDUUM_STATUS_SUCCESS)
    return nullptr;
  if (g.tuning && *g.tuning && residuum_load_tuning(h, g.tuning) != RESIDUUM_STATUS_SUCCESS) {
    const char *msg = "";
    residuum_get_last_error(h, nullptr, &msg);
    fprintf(stderr, "residuum_interpose: RESIDUUM_TUNING ignored: %s\n", msg);
  }
  if (const char *b = getenv("RESIDUUM_BUDGET"); b && *b) {
    const int budget = !strcmp(b, "performance") ? 0 : !strcmp(b, "balanced") ? 1 : !strcmp(b, "background") ? 2 : -1;
    if (budget < 0 || residuum_set_budget(h, residuum_budget(budget)) != RESIDUUM_STATUS_SUCCESS)
      fprintf(stderr, "residuum_interpose: RESIDUUM_BUDGET ignored: %s\n", b);
  }
  residuum_contract c = RESIDUUM_CONTRACT_INIT;
  c.accuracy = RESIDUUM_ACCURACY_NATIVE_COMPAT;
  if (const char *acc = getenv("RESIDUUM_ACCURACY"); acc && *acc) {
    if (!strcmp(acc, "compat"))
      c.accuracy = RESIDUUM_ACCURACY_NATIVE_COMPAT;
    else if (!strcmp(acc, "level"))
      c.accuracy = RESIDUUM_ACCURACY_NATIVE_LEVEL;
    else
      fprintf(stderr, "residuum_interpose: RESIDUUM_ACCURACY ignored: %s\n", acc);
  }
  if (g.limit)
    c.workspace_limit = size_t(strtoull(g.limit, nullptr, 10)) << 20;
  if (tensor) {
    c.allow_native_fallback = 0;
    if (!g.limit)
      // Measured with gpu4pyscf, which cuts its tensors to the memory that is free: with 1 GB it
      // took more and smaller pieces, which cost more than the larger workspace saved.
      c.workspace_limit = size_t(512) << 20;
  }
  if (g.refuse)
    c.workspace_limit = 1, c.allow_native_fallback = 0;
  if (residuum_set_contract(h, &c) != RESIDUUM_STATUS_SUCCESS) {
    residuum_destroy(h);
    return nullptr;
  }
  return h;
}
std::shared_ptr<Entry> entry_of(cublasHandle_t q) {
  State &g = state();
  std::lock_guard guard(g.lock);
  auto &e = g.map[q];
  if (!e)
    e = std::make_shared<Entry>();
  return e;
}

struct Call {
  cublasHandle_t q;
  cublasOperation_t ta, tb;
  int64_t m, n, k;
  const double *alpha, *A;
  int64_t lda;
  const double *B;
  int64_t ldb;
  const double *beta;
  double *C;
  int64_t ldc;
  int64_t sa = 0, sb = 0, sc = 0, batch = 1; // strided batch
  // Every pointer above is to interleaved complex numbers, lda, ldb, ldc count those.
  bool complex = false;
  bool tensor = false; // q is a cuTENSOR handle
  bool zero(const double *scalar) const { return scalar[0] == 0 && (!complex || scalar[1] == 0); }
  const char *type() const { return complex ? "\"type\":\"z\"," : tensor ? "\"type\":\"tensor\"," : ""; }
};
bool operation(cublasOperation_t t, residuum_op *out) {
  *out = t == CUBLAS_OP_N ? RESIDUUM_OP_N : t == CUBLAS_OP_T ? RESIDUUM_OP_T : RESIDUUM_OP_C;
  return t == CUBLAS_OP_N || t == CUBLAS_OP_T || t == CUBLAS_OP_C;
}
// Everything a call inherits from the caller's handle. Returns why it cannot be taken over.
const char *probe(const Call &c, cudaStream_t *stream, cublasPointerMode_t *mode) {
  cublasMath_t math;
  int sms;
  if (!c.q || cublasGetStream(c.q, stream) || cublasGetPointerMode(c.q, mode) ||
      cublasGetMathMode(c.q, &math) || cublasGetSmCountTarget(c.q, &sms))
    return "handle state";
  if (*mode != CUBLAS_POINTER_MODE_HOST && *mode != CUBLAS_POINTER_MODE_DEVICE)
    return "pointer mode";
  if (math & CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH || state().emulating)
    return "cuBLAS emulation";
  // Modes that only concern single precision change nothing here.
  const int single = CUBLAS_TF32_TENSOR_OP_MATH | CUBLAS_FP32_EMULATED_BF16X9_MATH |
                     CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION;
  if (math & ~single || (math & 3) == CUBLAS_PEDANTIC_MATH)
    return "math mode";
  if (sms > 0)
    return "SM count target"; // the caller keeps SMs free for something else
  cudaStreamCaptureStatus capture;
  if (cudaStreamIsCapturing(*stream, &capture))
    return "stream state";
  if (capture != cudaStreamCaptureStatusNone)
    return "graph capture";
  return nullptr;
}
void log_native(const Call &c, const char *why) {
  if (FILE *f = state().log)
    fprintf(f, "{%s\"m\":%lld,\"n\":%lld,\"k\":%lld,\"batch\":%lld,\"path\":\"cublas\",\"why\":\"%s\"}\n",
            c.type(), (long long)c.m, (long long)c.n, (long long)c.k, (long long)c.batch, why);
}
// ,"ms":{...} of the last call, or nothing if times are not wanted.
std::string stage_times(residuum_handle h) {
  residuum_diagnostics d;
  d.struct_size = sizeof d;
  if (!state().times || residuum_get_diagnostics(h, &d) != RESIDUUM_STATUS_SUCCESS)
    return "";
  char text[256];
  snprintf(text, sizeof text,
           ",\"ms\":{\"scan\":%.4f,\"sync\":%.4f,\"bound\":%.4f,\"encode\":%.4f,\"multiply\":%.4f,"
           "\"reconstruct\":%.4f,\"native\":%.4f,\"total\":%.4f}",
           d.scan_ms, d.sync_ms, d.bound_ms, d.encode_ms, d.multiply_ms, d.reconstruct_ms,
           d.native_ms, d.total_ms);
  return text;
}
void log_call(const Call &c, residuum_handle h) {
  FILE *f = state().log;
  residuum_plan_info i;
  i.struct_size = sizeof i;
  if (!f || residuum_get_plan_info(h, &i) != RESIDUUM_STATUS_SUCCESS)
    return;
  static const char *const paths[] = {"none", "trivial", "emulated", "native", "fixed"};
  static const char *const reasons[] = {"",     "non-finite", "not provable", "workspace",
                                        "arch", "other",      "small problem"};
  fprintf(f,
          "{%s\"m\":%lld,\"n\":%lld,\"k\":%lld,\"batch\":%lld,\"path\":\"%s\",\"why\":\"%s\",\"moduli\":%d,"
          "\"strassen\":%d,\"outliers\":%d,\"repaired\":%lld,\"scaled_k\":%lld,\"workspace\":%zu%s}\n",
          c.type(), (long long)c.m, (long long)c.n, (long long)c.k, (long long)c.batch, paths[i.path],
          reasons[i.fallback_reason], i.moduli, i.strassen, i.outliers, (long long)i.repaired, (long long)i.scaled_k, i.workspace_bytes,
          stage_times(h).c_str());
}
// Writes op(A) and op(B) of this call (of the first member of a batch), without padding, to
// call<number>.bin: a line of JSON, then the stored matrices A and B, column by column.
void save_operands(const Call &c, cudaStream_t stream) {
  State &g = state();
  if (!g.save || !*g.save || c.complex) // the file format is that of real matrices
    return;
  std::lock_guard guard(g.save_lock);
  const long long number = g.seen++;
  const bool ta = c.ta != CUBLAS_OP_N, tb = c.tb != CUBLAS_OP_N;
  const int64_t ra = ta ? c.k : c.m, ca = ta ? c.m : c.k, rb = tb ? c.n : c.k, cb = tb ? c.k : c.n;
  const double bytes = 8. * (double(ra) * double(ca) + double(rb) * double(cb));
  if (number % g.save_every || bytes > g.save_left || c.lda < ra || c.ldb < rb)
    return;
  std::vector<double> A(size_t(ra * ca)), B(size_t(rb * cb));
  const auto fetch = [&](std::vector<double> &to, const double *from, int64_t ld, int64_t rows,
                         int64_t cols) {
    return !cudaMemcpy2DAsync(to.data(), size_t(rows) * 8, from, size_t(ld) * 8, size_t(rows) * 8,
                              size_t(cols), cudaMemcpyDeviceToHost, stream);
  };
  const bool copied = fetch(A, c.A, c.lda, ra, ca) && fetch(B, c.B, c.ldb, rb, cb);
  if (cudaStreamSynchronize(stream) || !copied) {
    fprintf(stderr, "residuum_interpose: call %lld not saved: copy failed\n", number);
    return;
  }
  char name[32];
  snprintf(name, sizeof name, "/call%08lld.bin", number);
  const std::string path = std::string(g.save) + name, part = path + ".part";
  FILE *f = fopen(part.c_str(), "wb");
  bool ok = f && fprintf(f,
                         "{\"m\":%lld,\"n\":%lld,\"k\":%lld,\"ta\":%d,\"tb\":%d,\"batch\":%lld}\n",
                         (long long)c.m, (long long)c.n, (long long)c.k, ta, tb,
                         (long long)c.batch) > 0;
  ok = ok && fwrite(A.data(), 8, A.size(), f) == A.size() && fwrite(B.data(), 8, B.size(), f) == B.size();
  if (f)
    ok = !fclose(f) && ok;
  if (ok && !rename(part.c_str(), path.c_str())) {
    g.save_left -= bytes;
    return;
  }
  fprintf(stderr, "residuum_interpose: cannot write %s, nothing more is saved\n", path.c_str());
  remove(part.c_str());
  g.save_left = 0;
}
bool run(const Call &, residuum_op, residuum_op, cudaStream_t, cublasPointerMode_t, cublasStatus_t *);
// True if the call is done and *out is its status; false: nothing was written.
bool take(const Call &c, cublasStatus_t *out) {
  residuum_op ta, tb;
  cudaStream_t stream;
  cublasPointerMode_t mode;
  // Bad arguments and empty products: the status and semantics of cuBLAS itself.
  if (!operation(c.ta, &ta) || !operation(c.tb, &tb) || c.m <= 0 || c.n <= 0 || c.k <= 0 ||
      c.batch <= 0 || !c.alpha || !c.beta)
    return false;
  const char *why = probe(c, &stream, &mode);
  if (!why && mode == CUBLAS_POINTER_MODE_HOST && c.zero(c.alpha))
    why = "alpha = 0";
  if (why) {
    log_native(c, why);
    return false;
  }
  return run(c, ta, tb, stream, mode, out);
}
// With the scalars where mode says.
bool run(const Call &c, residuum_op ta, residuum_op tb, cudaStream_t stream, cublasPointerMode_t mode,
         cublasStatus_t *out) {
  save_operands(c, stream);
  State &g = state();
  const bool use_gate = g.circuit && !g.refuse && !(g.save && *g.save);
  // Bucket dimensions by 128 so screened grid blocks with slightly varying AO counts share a gate,
  // and keep gates in process-wide State so transient cuBLAS handles still benefit.
  const ShapeKey key{c.m >> 7, c.n >> 7, c.k >> 7, c.batch, uint8_t(ta), uint8_t(tb),
                     uint8_t(c.complex), uint8_t(c.tensor)};
  if (use_gate) {
    std::lock_guard gl(g.gate_lock);
    auto it = g.gates.find(key);
    if (it != g.gates.end() && it->second.skip_left > 0) {
      --it->second.skip_left;
      log_native(c, "circuit breaker");
      return false;
    }
  }
  const auto e = entry_of(c.q);
  std::lock_guard guard(e->busy);
  if (!e->h && !(e->h = open_handle(c.tensor))) {
    log_native(c, "no residuum handle");
    return false;
  }
  residuum_set_stream(e->h, stream);
  residuum_set_pointer_mode(e->h, mode == CUBLAS_POINTER_MODE_HOST ? RESIDUUM_POINTER_MODE_HOST
                                                                   : RESIDUUM_POINTER_MODE_DEVICE);
  // A batch of one is an ordinary product, for which there are more methods.
  const auto z = [](const double *x) { return reinterpret_cast<const residuum_complex *>(x); };
  const residuum_status s =
      c.complex ? residuum_zgemm(e->h, ta, tb, c.m, c.n, c.k, z(c.alpha), z(c.A), c.lda, z(c.B), c.ldb,
                                 z(c.beta), reinterpret_cast<residuum_complex *>(c.C), c.ldc)
      : c.batch == 1 ? residuum_dgemm(e->h, ta, tb, c.m, c.n, c.k, c.alpha, c.A, c.lda, c.B, c.ldb,
                                    c.beta, c.C, c.ldc)
                   : residuum_dgemm_strided_batched(e->h, ta, tb, c.m, c.n, c.k, c.alpha, c.A,
                                                    c.lda, c.sa, c.B, c.ldb, c.sb, c.beta, c.C,
                                                    c.ldc, c.sc, c.batch);
  auto record_gate = [&](bool failed_proof, bool succeeded_proof) {
    if (!use_gate)
      return;
    std::lock_guard gl(g.gate_lock);
    if (failed_proof) {
      if (g.gates.size() > 4096)
        g.gates.clear();
      ShapeGate &gate = g.gates[key];
      if (++gate.fails >= 3) {
        gate.cooldown = gate.cooldown ? std::min(gate.cooldown * 2, 64) : 8;
        gate.skip_left = gate.cooldown;
      }
    } else if (succeeded_proof) {
      auto it = g.gates.find(key);
      if (it != g.gates.end())
        it->second = {};
    }
  };
  if (s == RESIDUUM_STATUS_SUCCESS) {
    *out = CUBLAS_STATUS_SUCCESS;
    // C is written. An exception must not reach intercept(), which would have cuBLAS do it again.
    try {
      if (use_gate) {
        residuum_plan_info info;
        info.struct_size = sizeof info;
        if (residuum_get_plan_info(e->h, &info) == RESIDUUM_STATUS_SUCCESS) {
          const bool not_provable =
              info.path == RESIDUUM_PATH_NATIVE && info.fallback_reason == RESIDUUM_REASON_NOT_PROVABLE;
          const bool proved = info.path == RESIDUUM_PATH_EMULATED || info.path == RESIDUUM_PATH_TRIVIAL;
          record_gate(not_provable, proved);
        }
      }
      log_call(c, e->h);
    } catch (...) { // host memory, for the gate or the log
    }
    return true;
  }
  if (s == RESIDUUM_STATUS_CONTRACT_UNSATISFIABLE)
    record_gate(true, false);
  const char *msg = "";
  residuum_get_last_error(e->h, nullptr, &msg);
  log_native(c, msg);
  // A failed CUDA call may have left a part of C written. Computing it again would apply
  // beta twice, so the failure is reported instead, unless beta = 0.
  if (s != RESIDUUM_STATUS_EXECUTION_FAILED ||
      (mode == CUBLAS_POINTER_MODE_HOST && c.zero(c.beta)))
    return false;
  *out = CUBLAS_STATUS_EXECUTION_FAILED;
  return true;
}
bool intercept(const Call &c, cublasStatus_t *out) {
  if (inside || !state().on)
    return false;
  Inside mark;
  try {
    return take(c, out);
  } catch (...) { // host memory, before residuum was called
    return false;
  }
}
// The binary64 case of the ...Ex functions is DGEMM, with complex types ZGEMM; every other one
// is not ours. Pedantic, emulated and autotuned products were asked for explicitly.
bool binary64(cudaDataType a, cudaDataType b, cudaDataType c, cublasComputeType_t type,
              cublasGemmAlgo_t algo, cudaDataType want = CUDA_R_64F) {
  return a == want && b == want && c == want && type == CUBLAS_COMPUTE_64F &&
         (algo == CUBLAS_GEMM_DEFAULT || algo == CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}
const double *real64(const void *x) { return static_cast<const double *>(x); }
bool intercept_complex(cublasHandle_t q, cublasOperation_t ta, cublasOperation_t tb, int64_t m,
                       int64_t n, int64_t k, const void *alpha, const void *A, int64_t lda,
                       const void *B, int64_t ldb, const void *beta, void *C, int64_t ldc,
                       cublasStatus_t *out) {
  Call c{q, ta, tb, m, n, k, real64(alpha), real64(A), lda, real64(B), ldb, real64(beta),
         static_cast<double *>(C), ldc};
  c.complex = true;
  return intercept(c, out);
}
} // namespace

namespace residuum::interpose {
bool active() { return state().on && !inside; }
// By the measured time model, as residuum decides it for cuBLAS calls. The members of a batch
// that have gaps, or are transposed the wrong way, are packed first: up to 1.6 times the cost
// per element of A and B (experiments/2026-12-24_track_n, shapes of a DF-MP2).
bool pays(const Product &p) {
  static const auto tuning = [] {
    auto t = std::make_unique<dispatch::Tuning>();
    const char *path = state().tuning;
    return path && *path && !dispatch::tuning_load(path, t.get()) ? std::move(t) : nullptr;
  }();
  if (!tuning)
    return true;
  dispatch::Tuning t = *tuning;
  if (p.batch > 1 && !(p.ta && p.sa == p.lda * p.m && !p.tb && p.sb == p.ldb * p.n))
    t.ours[1] *= 1.6;
  return !dispatch::small_problem(t, {p.m, p.n, p.k, p.ta, p.tb}, Contract{}, p.batch);
}
Outcome multiply(void *owner, cudaStream_t s, const Product &p, const double *alpha, const double *A,
                 const double *B, const double *beta, double *C) {
  if (p.swapped)
    std::swap(A, B);
  Call c{static_cast<cublasHandle_t>(owner), p.ta ? CUBLAS_OP_T : CUBLAS_OP_N, p.tb ? CUBLAS_OP_T : CUBLAS_OP_N,
         p.m, p.n, p.k, alpha, A, p.lda, B, p.ldb, beta, C, p.ldc, p.sa, p.sb, p.sc, p.batch};
  c.tensor = true;
  cudaStreamCaptureStatus capture;
  const char *why = c.zero(alpha)                                                     ? "alpha = 0"
                    : cudaStreamIsCapturing(s, &capture)                              ? "stream state"
                    : capture != cudaStreamCaptureStatusNone                          ? "graph capture"
                    : !pays(p)                                                        ? "small problem"
                                                                                      : nullptr;
  if (why) {
    log_native(c, why);
    return Outcome::Refused;
  }
  Inside mark;
  cublasStatus_t status;
  if (!run(c, p.ta ? RESIDUUM_OP_T : RESIDUUM_OP_N, p.tb ? RESIDUUM_OP_T : RESIDUUM_OP_N, s,
           CUBLAS_POINTER_MODE_HOST, &status))
    return Outcome::Refused;
  return status == CUBLAS_STATUS_SUCCESS ? Outcome::Done : Outcome::Failed;
}
void not_a_product(const char *why) {
  Call c{};
  c.tensor = true;
  log_native(c, why);
}
void forget(void *owner) {
  std::shared_ptr<Entry> e;
  {
    std::lock_guard guard(state().lock);
    if (auto it = state().map.find(static_cast<cublasHandle_t>(owner)); it != state().map.end())
      e = std::move(it->second), state().map.erase(it);
  }
  Inside mark; // residuum destroys a cuBLAS handle of its own
  e.reset();
}
} // namespace residuum::interpose

// Each function: take the call over, or hand the same arguments to cuBLAS.
#define FORWARD(name, type, ...)                                                                    \
  static const auto f = real<type>(name);                                                          \
  return f(__VA_ARGS__)
#define DGEMM(suffix, Int)                                                                          \
  cublasStatus_t cublasDgemm_v2##suffix(                                                           \
      cublasHandle_t q, cublasOperation_t ta, cublasOperation_t tb, Int m, Int n, Int k,           \
      const double *alpha, const double *A, Int lda, const double *B, Int ldb, const double *beta, \
      double *C, Int ldc) {                                                                        \
    cublasStatus_t s;                                                                              \
    if (intercept({q, ta, tb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc}, &s))                  \
      return s;                                                                                    \
    FORWARD("cublasDgemm_v2" #suffix, Dgemm<Int>, q, ta, tb, m, n, k, alpha, A, lda, B, ldb, beta, \
            C, ldc);                                                                               \
  }                                                                                                \
  cublasStatus_t cublasGemmEx##suffix(                                                             \
      cublasHandle_t q, cublasOperation_t ta, cublasOperation_t tb, Int m, Int n, Int k,           \
      const void *alpha, const void *A, cudaDataType at, Int lda, const void *B, cudaDataType bt,  \
      Int ldb, const void *beta, void *C, cudaDataType ct, Int ldc, cublasComputeType_t type,      \
      cublasGemmAlgo_t algo) {                                                                     \
    cublasStatus_t s;                                                                              \
    if (binary64(at, bt, ct, type, algo) &&                                                        \
        intercept({q, ta, tb, m, n, k, real64(alpha), real64(A), lda, real64(B), ldb,              \
                   real64(beta), static_cast<double *>(C), ldc},                                   \
                  &s))                                                                             \
      return s;                                                                                    \
    if (binary64(at, bt, ct, type, algo, CUDA_C_64F) &&                                            \
        intercept_complex(q, ta, tb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc, &s))            \
      return s;                                                                                    \
    FORWARD("cublasGemmEx" #suffix, GemmEx<Int>, q, ta, tb, m, n, k, alpha, A, at, lda, B, bt,     \
            ldb, beta, C, ct, ldc, type, algo);                                                    \
  }
#define ZGEMM(suffix, Int)                                                                          \
  cublasStatus_t cublasZgemm_v2##suffix(                                                           \
      cublasHandle_t q, cublasOperation_t ta, cublasOperation_t tb, Int m, Int n, Int k,           \
      const cuDoubleComplex *alpha, const cuDoubleComplex *A, Int lda, const cuDoubleComplex *B,   \
      Int ldb, const cuDoubleComplex *beta, cuDoubleComplex *C, Int ldc) {                         \
    cublasStatus_t s;                                                                              \
    if (intercept_complex(q, ta, tb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc, &s))            \
      return s;                                                                                    \
    FORWARD("cublasZgemm_v2" #suffix, Zgemm<Int>, q, ta, tb, m, n, k, alpha, A, lda, B, ldb, beta, \
            C, ldc);                                                                               \
  }
#define DGEMM_BATCH(suffix, Int)                                                                    \
  cublasStatus_t cublasDgemmStridedBatched##suffix(                                                \
      cublasHandle_t q, cublasOperation_t ta, cublasOperation_t tb, Int m, Int n, Int k,           \
      const double *alpha, const double *A, Int lda, Stride sa, const double *B, Int ldb,          \
      Stride sb, const double *beta, double *C, Int ldc, Stride sc, Int batch) {                   \
    cublasStatus_t s;                                                                              \
    if (intercept({q, ta, tb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc, sa, sb, sc, batch},    \
                  &s))                                                                             \
      return s;                                                                                    \
    using F = DgemmBatch<Int>;                                                             \
    FORWARD("cublasDgemmStridedBatched" #suffix, F, q, ta, tb, m, n, k, alpha, A, lda, sa, B, ldb, \
            sb, beta, C, ldc, sc, batch);                                                          \
  }                                                                                                \
  cublasStatus_t cublasGemmStridedBatchedEx##suffix(                                               \
      cublasHandle_t q, cublasOperation_t ta, cublasOperation_t tb, Int m, Int n, Int k,           \
      const void *alpha, const void *A, cudaDataType at, Int lda, Stride sa, const void *B,        \
      cudaDataType bt, Int ldb, Stride sb, const void *beta, void *C, cudaDataType ct, Int ldc,    \
      Stride sc, Int batch, cublasComputeType_t type, cublasGemmAlgo_t algo) {                     \
    cublasStatus_t s;                                                                              \
    if (binary64(at, bt, ct, type, algo) &&                                                        \
        intercept({q, ta, tb, m, n, k, real64(alpha), real64(A), lda, real64(B), ldb,              \
                   real64(beta), static_cast<double *>(C), ldc, sa, sb, sc, batch},                \
                  &s))                                                                             \
      return s;                                                                                    \
    using F = GemmBatchEx<Int>;                                                            \
    FORWARD("cublasGemmStridedBatchedEx" #suffix, F, q, ta, tb, m, n, k, alpha, A, at, lda, sa, B, \
            bt, ldb, sb, beta, C, ct, ldc, sc, batch, type, algo);                                 \
  }

extern "C" {
DGEMM(, int)
DGEMM(_64, int64_t)
ZGEMM(, int)
ZGEMM(_64, int64_t)
DGEMM_BATCH(, int)
DGEMM_BATCH(_64, int64_t)
// Only to release what belongs to the handle, whose address may be used again.
cublasStatus_t cublasDestroy_v2(cublasHandle_t q) {
  static const auto destroy = real<Destroy>("cublasDestroy_v2");
  if (!inside && state().on) {
    residuum::interpose::forget(q);
  }
  return destroy(q);
}
}
