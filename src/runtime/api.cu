// The C ABI (B-book Task 21): argument and version checks around runtime.h.
// No exception and no C++ type crosses this file.
#include "runtime/runtime.h"
#include <bit>
#include <cmath>
#include <cstring>
#include <memory>
#include <new>
#include <residuum/blas.h>
using namespace residuum;
using blas::DgemmPath;
using blas::M1Status;
using dispatch::KernelPlan;
using dispatch::ProblemDesc;
using dispatch::RejectReason;
using dispatch::Scheme;

struct residuum_plan_object {
  KernelPlan plan;
  ProblemDesc desc;
};
struct residuum_context {
  runtime::Handle *rt = nullptr;
  int device = 0;
  cudaStream_t stream = nullptr;
  residuum_contract contract = RESIDUUM_CONTRACT_INIT;
  residuum_pointer_mode mode = RESIDUUM_POINTER_MODE_HOST;
  residuum_budget budget = RESIDUUM_BUDGET_PERFORMANCE;
  bool fixed = false;
  residuum_plan_object plan{}; // the fixed plan
  bool called = false, batched = false; // batched: also complex, there is no plan to reuse
  ProblemDesc last{};
  DgemmPath path = DgemmPath::None;
  double *scalars = nullptr; // pinned, alpha and beta read back
  int param = 0;
  const char *message = "no error";
};
namespace {
// residuum_prepared_object is runtime::Prepared under another name.
runtime::Prepared *unwrap(residuum_prepared p) { return reinterpret_cast<runtime::Prepared *>(p); }

residuum_status fail(residuum_handle h, residuum_status s, const char *msg, int param = 0) {
  h->param = param;
  h->message = msg;
  return s;
}
residuum_status bad(residuum_handle h, const char *msg, int param = 0) {
  return fail(h, RESIDUUM_STATUS_INVALID_VALUE, msg, param);
}
residuum_status translate(residuum_handle h, int rc) {
  switch (M1Status(rc)) {
  case M1Status::Ok:
    return RESIDUUM_STATUS_SUCCESS;
  case M1Status::InvalidValue:
    return bad(h, "invalid argument");
  case M1Status::NonFinite:
    return fail(h, RESIDUUM_STATUS_CONTRACT_UNSATISFIABLE,
                "an operand contains Inf or NaN and the native fallback is off");
  case M1Status::PlanRejected:
    return fail(h, RESIDUUM_STATUS_CONTRACT_UNSATISFIABLE,
                "the contract cannot be proved for these data within the workspace limit "
                "and the native fallback is off");
  case M1Status::AllocFailed:
    return fail(h, RESIDUUM_STATUS_ALLOC_FAILED, "out of device memory");
  case M1Status::NotSupported:
    return fail(h, RESIDUUM_STATUS_NOT_SUPPORTED,
                "not supported: a dimension above 2^31 - 1, or an operation that has to "
                "wait during graph capture");
  default:
    return fail(h, RESIDUUM_STATUS_EXECUTION_FAILED, "a CUDA or cuBLAS call failed");
  }
}
// Runs f and keeps exceptions (allocation of host memory) inside.
template <class F> residuum_status guarded(residuum_handle h, F &&f) {
  if (!h)
    return RESIDUUM_STATUS_NOT_INITIALIZED;
  try {
    return f();
  } catch (const std::bad_alloc &) {
    return fail(h, RESIDUUM_STATUS_ALLOC_FAILED, "out of host memory");
  } catch (...) {
    return fail(h, RESIDUUM_STATUS_EXECUTION_FAILED, "internal error");
  }
}
// First thing in every product: whatever happens to it, the state of the call before is gone.
void begin(residuum_handle h) {
  runtime::forget_call(h->rt);
  h->called = true;
  h->batched = false;
  h->path = DgemmPath::None;
}
residuum_status on_device(residuum_handle h) {
  int device = -1;
  if (cudaGetDevice(&device))
    return fail(h, RESIDUUM_STATUS_EXECUTION_FAILED, "no CUDA device");
  return device == h->device ? RESIDUUM_STATUS_SUCCESS
                             : bad(h, "the current device is not the device of the handle");
}
// Versioned structs. Reading: missing fields keep the defaults already in *dst.
template <class T> bool read_struct(const T *src, T *dst) {
  size_t size = src->struct_size;
  if (size < sizeof(size_t))
    return false;
  const auto *bytes = reinterpret_cast<const unsigned char *>(src);
  for (size_t i = sizeof(T); i < size; ++i)
    if (bytes[i])
      return false; // a field this library does not know is in use
  std::memcpy(dst, src, size < sizeof(T) ? size : sizeof(T));
  dst->struct_size = sizeof(T);
  return true;
}
// Writing: only what the caller has room for; what the library does not know is 0.
template <class T> bool write_struct(T value, T *dst) {
  const size_t size = dst->struct_size;
  if (size < sizeof(size_t))
    return false;
  value.struct_size = size;
  std::memcpy(dst, &value, size < sizeof(T) ? size : sizeof(T));
  if (size > sizeof(T))
    std::memset(reinterpret_cast<unsigned char *>(dst) + sizeof(T), 0, size - sizeof(T));
  return true;
}
Contract internal(const residuum_contract &c) {
  return {Accuracy(c.accuracy), c.atol, c.rtol, c.workspace_limit};
}
int path_of(DgemmPath p) {
  switch (p) {
  case DgemmPath::QuickReturn:
  case DgemmPath::BetaOnly:
    return RESIDUUM_PATH_TRIVIAL;
  case DgemmPath::Emulated:
    return RESIDUUM_PATH_EMULATED;
  case DgemmPath::Native:
    return RESIDUUM_PATH_NATIVE;
  case DgemmPath::Fixed:
    return RESIDUUM_PATH_FIXED;
  default:
    return RESIDUUM_PATH_NONE;
  }
}
int reason_of(const KernelPlan &p, DgemmPath path) {
  if (path != DgemmPath::Native)
    return RESIDUUM_REASON_NONE;
  switch (p.fallback_reason) {
  case RejectReason::NonFinite:
    return RESIDUUM_REASON_NON_FINITE;
  case RejectReason::PBasisExhausted:
  case RejectReason::ContractNotProvable:
    return RESIDUUM_REASON_NOT_PROVABLE;
  case RejectReason::Workspace:
    return RESIDUUM_REASON_WORKSPACE;
  case RejectReason::UnsupportedArch:
    return RESIDUUM_REASON_ARCH;
  case RejectReason::SmallProblem:
    return RESIDUUM_REASON_SMALL_PROBLEM;
  default:
    return RESIDUUM_REASON_OTHER;
  }
}
int transposed(residuum_op op) { return op == RESIDUUM_OP_N ? 0 : 1; }
bool valid(residuum_op op) { return op >= RESIDUUM_OP_N && op <= RESIDUUM_OP_C; }

// For calls that wait anyway. With the values at hand device scalars follow the same
// rules as host scalars.
residuum_status read_scalars(residuum_handle h, const double *alpha, const double *beta,
                             double *av, double *bv, size_t parts = 1) {
  if (h->mode == RESIDUUM_POINTER_MODE_HOST) {
    std::memcpy(av, alpha, parts * 8);
    std::memcpy(bv, beta, parts * 8);
    return RESIDUUM_STATUS_SUCCESS;
  }
  cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(h->stream, &st) || st != cudaStreamCaptureStatusNone)
    return translate(h, int(M1Status::NotSupported));
  if (cudaMemcpyAsync(h->scalars, alpha, parts * 8, cudaMemcpyDeviceToHost, h->stream) ||
      cudaMemcpyAsync(h->scalars + 2, beta, parts * 8, cudaMemcpyDeviceToHost, h->stream) ||
      cudaStreamSynchronize(h->stream))
    return translate(h, int(M1Status::ExecutionFailed));
  std::memcpy(av, h->scalars, parts * 8);
  std::memcpy(bv, h->scalars + 2, parts * 8);
  return RESIDUUM_STATUS_SUCCESS;
}

residuum_status dgemm(residuum_handle h, residuum_op ta, residuum_op tb, int64_t m, int64_t n,
                      int64_t k, const double *alpha, runtime::Prepared *pa, const double *A,
                      int64_t lda, runtime::Prepared *pb, const double *B, int64_t ldb,
                      const double *beta, double *C, int64_t ldc) {
  begin(h);
  if (auto s = on_device(h); s != RESIDUUM_STATUS_SUCCESS)
    return s;
  if (!valid(ta))
    return bad(h, "transa is not a residuum_op", 1);
  if (!valid(tb))
    return bad(h, "transb is not a residuum_op", 2);
  if (!alpha)
    return bad(h, "alpha is NULL", 6);
  if (!beta)
    return bad(h, "beta is NULL", 11);
  if (h->fixed) {
    const ProblemDesc &d = h->plan.desc;
    if (m != d.m || n != d.n || k != d.k || transposed(ta) != d.trans_a ||
        transposed(tb) != d.trans_b)
      return bad(h, "the fixed plan was made for another shape or transposition");
  }
  runtime::Options o;
  o.a = pa;
  o.b = pb;
  o.allow_native = h->contract.allow_native_fallback != 0;
  o.fixed = h->fixed ? &h->plan.plan : nullptr;
  double av = 0, bv = 0;
  if (h->mode == RESIDUUM_POINTER_MODE_DEVICE && h->fixed) {
    o.alpha_at = alpha;
    o.beta_at = beta;
  } else if (auto s = read_scalars(h, alpha, beta, &av, &bv); s != RESIDUUM_STATUS_SUCCESS) {
    return s;
  }
  const int rc =
      runtime::dgemm(h->rt, h->stream, internal(h->contract), ta == RESIDUUM_OP_N ? 'N' : 'T',
                     tb == RESIDUUM_OP_N ? 'N' : 'T', m, n, k, av, A, lda, B, ldb, bv, C, ldc, o);
  h->last = {m, n, k, transposed(ta), transposed(tb)};
  if (!rc) {
    h->path = runtime::last_call(h->rt).path;
    return RESIDUUM_STATUS_SUCCESS;
  }
  const blas::DgemmDiag &d = runtime::last_call(h->rt);
  if (M1Status(rc) == M1Status::InvalidValue && d.bad_arg) {
    static const char *const names[] = {
        "", "invalid transa", "invalid transb", "m < 0", "n < 0", "k < 0", "invalid alpha",
        "A is NULL, or the prepared operand does not fit this call", "lda is too small",
        "B is NULL, or the prepared operand does not fit this call", "ldb is too small",
        "invalid beta", "C is NULL", "ldc is too small"};
    return bad(h, names[d.bad_arg], d.bad_arg);
  }
  if (M1Status(rc) == M1Status::PlanRejected) {
    if (h->fixed && d.kernel_plan.scheme != Scheme::Native)
      return bad(h, "the fixed plan does not fit this call, the contract or the workspace limit");
    if (d.kernel_plan.fallback_reason == RejectReason::UnsupportedArch)
      return fail(h, RESIDUUM_STATUS_ARCH_MISMATCH,
                  "this GPU is only supported through the native fallback, which is off");
  }
  return translate(h, rc);
}
residuum_status zgemm(residuum_handle h, residuum_op ta, residuum_op tb, const double *alpha,
                      const double *beta, runtime::ComplexArgs x) {
  begin(h);
  if (auto s = on_device(h); s != RESIDUUM_STATUS_SUCCESS)
    return s;
  if (!valid(ta))
    return bad(h, "transa is not a residuum_op", 1);
  if (!valid(tb))
    return bad(h, "transb is not a residuum_op", 2);
  if (!alpha)
    return bad(h, "alpha is NULL", 6);
  if (!beta)
    return bad(h, "beta is NULL", 11);
  if (h->fixed)
    return fail(h, RESIDUUM_STATUS_NOT_SUPPORTED, "complex calls do not take a fixed plan");
  if (auto s = read_scalars(h, alpha, beta, x.alpha, x.beta, 2); s != RESIDUUM_STATUS_SUCCESS)
    return s;
  x.transa = "NTC"[ta];
  x.transb = "NTC"[tb];
  const int rc = runtime::zgemm(h->rt, h->stream, internal(h->contract), x,
                                h->contract.allow_native_fallback != 0);
  h->batched = true;
  const blas::DgemmDiag &d = runtime::last_call(h->rt);
  h->path = rc ? DgemmPath::None : d.path;
  if (M1Status(rc) == M1Status::InvalidValue && d.bad_arg)
    return bad(h, "invalid shape, leading dimension or NULL pointer", d.bad_arg);
  if (M1Status(rc) == M1Status::PlanRejected &&
      d.kernel_plan.fallback_reason == RejectReason::UnsupportedArch)
    return fail(h, RESIDUUM_STATUS_ARCH_MISMATCH,
                "this GPU is only supported through the native fallback, which is off");
  return translate(h, rc);
}
// position: argument position in the C signature of the internal ones 1 ... 13, then
// batch, then the strides.
residuum_status dgemm_batched(residuum_handle h, residuum_op ta, residuum_op tb,
                              const double *alpha, const double *beta, blas::BatchedArgs x,
                              const int (&position)[16]) {
  begin(h);
  if (auto s = on_device(h); s != RESIDUUM_STATUS_SUCCESS)
    return s;
  if (!valid(ta))
    return bad(h, "transa is not a residuum_op", 1);
  if (!valid(tb))
    return bad(h, "transb is not a residuum_op", 2);
  if (!alpha)
    return bad(h, "alpha is NULL", position[6]);
  if (!beta)
    return bad(h, "beta is NULL", position[11]);
  if (h->fixed)
    return fail(h, RESIDUUM_STATUS_NOT_SUPPORTED, "batched calls do not take a fixed plan");
  if (auto s = read_scalars(h, alpha, beta, &x.alpha, &x.beta); s != RESIDUUM_STATUS_SUCCESS)
    return s;
  x.transa = ta == RESIDUUM_OP_N ? 'N' : 'T';
  x.transb = tb == RESIDUUM_OP_N ? 'N' : 'T';
  const int rc = runtime::dgemm_batched(h->rt, h->stream, internal(h->contract), x,
                                        h->contract.allow_native_fallback != 0);
  h->batched = true;
  const blas::DgemmDiag &d = runtime::last_call(h->rt);
  h->path = rc ? DgemmPath::None : d.path;
  if (M1Status(rc) == M1Status::InvalidValue && d.bad_arg)
    return bad(h, "invalid shape, leading dimension, stride, batch size or NULL pointer",
               position[d.bad_arg]);
  if (M1Status(rc) == M1Status::PlanRejected &&
      d.kernel_plan.fallback_reason == RejectReason::UnsupportedArch)
    return fail(h, RESIDUUM_STATUS_ARCH_MISMATCH,
                "this GPU is only supported through the native fallback, which is off");
  return translate(h, rc);
}
} // namespace

extern "C" {
void residuum_get_version(int *major, int *minor, int *patch) {
  if (major)
    *major = RESIDUUM_VERSION_MAJOR;
  if (minor)
    *minor = RESIDUUM_VERSION_MINOR;
  if (patch)
    *patch = RESIDUUM_VERSION_PATCH;
}
const char *residuum_status_string(residuum_status s) {
  switch (s) {
  case RESIDUUM_STATUS_SUCCESS:
    return "success";
  case RESIDUUM_STATUS_NOT_INITIALIZED:
    return "the handle is NULL";
  case RESIDUUM_STATUS_INVALID_VALUE:
    return "invalid value";
  case RESIDUUM_STATUS_ALLOC_FAILED:
    return "allocation failed";
  case RESIDUUM_STATUS_ARCH_MISMATCH:
    return "unsupported GPU architecture";
  case RESIDUUM_STATUS_EXECUTION_FAILED:
    return "execution failed";
  case RESIDUUM_STATUS_NOT_SUPPORTED:
    return "not supported";
  case RESIDUUM_STATUS_CONTRACT_UNSATISFIABLE:
    return "the accuracy contract cannot be satisfied";
  }
  return "unknown status";
}
residuum_status residuum_create(residuum_handle *out, int device) {
  if (!out)
    return RESIDUUM_STATUS_INVALID_VALUE;
  *out = nullptr;
  int before = 0, count = 0;
  if (cudaGetDeviceCount(&count) || cudaGetDevice(&before))
    return RESIDUUM_STATUS_EXECUTION_FAILED;
  if (device < 0 || device >= count)
    return RESIDUUM_STATUS_INVALID_VALUE;
  std::unique_ptr<residuum_context> h(new (std::nothrow) residuum_context);
  if (!h)
    return RESIDUUM_STATUS_ALLOC_FAILED;
  h->device = device;
  const residuum_status s = guarded(h.get(), [&] {
    if (cudaSetDevice(device) || runtime::create(&h->rt) ||
        cudaMallocHost(&h->scalars, 4 * sizeof(double)))
      return RESIDUUM_STATUS_EXECUTION_FAILED;
    return RESIDUUM_STATUS_SUCCESS;
  });
  if (s != RESIDUUM_STATUS_SUCCESS)
    runtime::destroy(h->rt);
  else
    *out = h.release();
  cudaSetDevice(before);
  return s;
}
residuum_status residuum_destroy(residuum_handle h) {
  if (!h)
    return RESIDUUM_STATUS_NOT_INITIALIZED;
  int before = 0;
  bool ok = !cudaGetDevice(&before) && !cudaSetDevice(h->device);
  ok = !runtime::destroy(h->rt) && ok;
  ok = !cudaFreeHost(h->scalars) && ok;
  cudaSetDevice(before);
  delete h;
  return ok ? RESIDUUM_STATUS_SUCCESS : RESIDUUM_STATUS_EXECUTION_FAILED;
}
residuum_status residuum_set_stream(residuum_handle h, cudaStream_t s) {
  return guarded(h, [&] {
    h->stream = s;
    return RESIDUUM_STATUS_SUCCESS;
  });
}
residuum_status residuum_get_stream(residuum_handle h, cudaStream_t *s) {
  return guarded(h, [&] {
    if (!s)
      return bad(h, "the output pointer is NULL");
    *s = h->stream;
    return RESIDUUM_STATUS_SUCCESS;
  });
}
residuum_status residuum_set_contract(residuum_handle h, const residuum_contract *c) {
  return guarded(h, [&] {
    if (!c)
      return bad(h, "the contract is NULL");
    residuum_contract x = RESIDUUM_CONTRACT_INIT;
    if (!read_struct(c, &x))
      return bad(h, "struct_size is not set, or a field unknown to this version is used");
    auto tolerance = [](double t) { return std::isfinite(t) && t >= 0; };
    if (x.accuracy < RESIDUUM_ACCURACY_NATIVE_COMPAT || x.accuracy > RESIDUUM_ACCURACY_NATIVE_LEVEL)
      return bad(h, "unknown accuracy");
    if (x.accuracy == RESIDUUM_ACCURACY_BOUNDED && (!tolerance(x.atol) || !tolerance(x.rtol)))
      return bad(h, "atol and rtol must be finite and not negative");
    if (x.specials != RESIDUUM_SPECIALS_NATIVE)
      return bad(h, "unknown policy for special values");
    h->contract = x;
    return RESIDUUM_STATUS_SUCCESS;
  });
}
residuum_status residuum_get_contract(residuum_handle h, residuum_contract *c) {
  return guarded(h, [&] {
    return c && write_struct(h->contract, c) ? RESIDUUM_STATUS_SUCCESS
                                             : bad(h, "NULL, or struct_size is not set");
  });
}
residuum_status residuum_set_pointer_mode(residuum_handle h, residuum_pointer_mode m) {
  return guarded(h, [&] {
    if (m != RESIDUUM_POINTER_MODE_HOST && m != RESIDUUM_POINTER_MODE_DEVICE)
      return bad(h, "unknown pointer mode");
    h->mode = m;
    return RESIDUUM_STATUS_SUCCESS;
  });
}
residuum_status residuum_set_budget(residuum_handle h, residuum_budget b) {
  return guarded(h, [&] {
    if (runtime::set_budget(h->rt, runtime::Budget(int(b))))
      return bad(h, "not a budget");
    h->budget = b;
    return RESIDUUM_STATUS_SUCCESS;
  });
}
residuum_status residuum_get_budget(residuum_handle h, residuum_budget *b) {
  return guarded(h, [&] {
    if (!b)
      return bad(h, "the output pointer is NULL");
    *b = h->budget;
    return RESIDUUM_STATUS_SUCCESS;
  });
}
residuum_status residuum_get_pointer_mode(residuum_handle h, residuum_pointer_mode *m) {
  return guarded(h, [&] {
    if (!m)
      return bad(h, "the output pointer is NULL");
    *m = h->mode;
    return RESIDUUM_STATUS_SUCCESS;
  });
}
residuum_status residuum_get_last_error(residuum_handle h, int *param, const char **msg) {
  if (!h)
    return RESIDUUM_STATUS_NOT_INITIALIZED;
  if (param)
    *param = h->param;
  if (msg)
    *msg = h->message;
  return RESIDUUM_STATUS_SUCCESS;
}
residuum_status residuum_get_plan_info(residuum_handle h, residuum_plan_info *info) {
  return guarded(h, [&] {
    KernelPlan p;
    if (!info || !h->called || runtime::plan_info(h->rt, &p))
      return bad(h, "NULL, or no call was made yet");
    residuum_plan_info x{};
    x.path = path_of(h->path);
    x.fallback_reason = reason_of(p, h->path);
    if (h->path == DgemmPath::Emulated || h->path == DgemmPath::Fixed) {
      x.moduli = p.basis_s;
      x.bits_a = p.qa;
      x.bits_b = p.qb;
      x.block_m = p.block_m;
      x.block_n = p.block_n;
      x.block_k = p.block_k;
      x.strassen = p.strassen;
      x.outliers = p.outliers;
      x.windows = std::popcount(p.windows);
      x.prepared = p.prepared;
      x.workspace_bytes = size_t(p.workspace_bytes);
      x.repaired = p.repaired;
      x.scaled_k = p.scaled_k;
    }
    return write_struct(x, info) ? RESIDUUM_STATUS_SUCCESS : bad(h, "struct_size is not set");
  });
}
residuum_status residuum_get_diagnostics(residuum_handle h, residuum_diagnostics *out) {
  return guarded(h, [&] {
    if (!out || !h->called || out->struct_size < sizeof(size_t))
      return bad(h, "NULL, struct_size is not set, or no call was made yet");
    runtime::Diagnostics d;
    if (int rc = runtime::diagnostics(h->rt, &d))
      return translate(h, rc);
    using runtime::Stage;
    auto ms = [&](Stage s) { return double(d.ms[int(s)]); };
    residuum_diagnostics x{};
    x.path = path_of(h->path);
    x.fallback_reason = reason_of(d.plan, h->path);
    x.contract_proved = h->path != DgemmPath::None && d.proved;
    x.contract_estimated = h->path != DgemmPath::None && d.estimated;
    x.workspace_bytes = d.workspace_bytes;
    x.statistics_bytes = d.head_bytes;
    x.scan_ms = ms(Stage::Scan);
    x.sync_ms = ms(Stage::Sync);
    x.bound_ms = ms(Stage::Product);
    x.encode_ms = ms(Stage::Encode);
    x.multiply_ms = ms(Stage::Modgemm);
    x.reconstruct_ms = ms(Stage::Crt);
    x.native_ms = ms(Stage::Native);
    x.total_ms = ms(Stage::Total);
    write_struct(x, out);
    return RESIDUUM_STATUS_SUCCESS;
  });
}
residuum_status residuum_load_tuning(residuum_handle h, const char *path) {
  return guarded(h, [&] {
    switch (M1Status(runtime::load_tuning(h->rt, path))) {
    case M1Status::Ok:
      return RESIDUUM_STATUS_SUCCESS;
    case M1Status::NotSupported:
      return fail(h, RESIDUUM_STATUS_NOT_SUPPORTED,
                  "the tuning file belongs to another GPU model or library version");
    case M1Status::InvalidValue:
      return bad(h, "the tuning file cannot be read or is malformed");
    default:
      return fail(h, RESIDUUM_STATUS_EXECUTION_FAILED, "the device has no name");
    }
  });
}
residuum_status residuum_get_plan(residuum_handle h, residuum_plan *out) {
  return guarded(h, [&] {
    if (!out)
      return bad(h, "the output pointer is NULL");
    *out = nullptr;
    KernelPlan p;
    if (h->batched || (h->path != DgemmPath::Emulated && h->path != DgemmPath::Native &&
         h->path != DgemmPath::Fixed) ||
        runtime::plan_info(h->rt, &p))
      return bad(h, "the last call failed, was a batch or complex, or needed no plan");
    if (p.pairwise || p.scaled_k)
      return fail(h, RESIDUUM_STATUS_NOT_SUPPORTED,
                  "the plan proves or repairs single elements, or cuts K into panels with scales of "
                  "their own: that depends on the data and cannot be repeated without waiting");
    *out = new residuum_plan_object{p, h->last};
    return RESIDUUM_STATUS_SUCCESS;
  });
}
residuum_status residuum_set_plan(residuum_handle h, residuum_plan plan) {
  return guarded(h, [&] {
    h->fixed = plan != nullptr;
    if (plan)
      h->plan = *plan;
    return RESIDUUM_STATUS_SUCCESS;
  });
}
residuum_status residuum_plan_destroy(residuum_plan plan) {
  delete plan;
  return RESIDUUM_STATUS_SUCCESS;
}
residuum_status residuum_reserve(residuum_handle h) {
  return guarded(h, [&] {
    if (auto s = on_device(h); s != RESIDUUM_STATUS_SUCCESS)
      return s;
    if (!h->fixed || h->plan.plan.scheme != Scheme::ModularCRT || h->plan.plan.prepared)
      return bad(h, "needs a fixed plan that is neither native nor for prepared operands");
    return translate(h, runtime::reserve(h->rt, h->plan.plan, h->plan.desc,
                                         h->contract.allow_native_fallback != 0));
  });
}
residuum_status residuum_prepare(residuum_handle h, residuum_role role, residuum_op op,
                                 int64_t rows, int64_t cols, const double *X, int64_t ld,
                                 residuum_prepared *out) {
  return guarded(h, [&] {
    if (auto s = on_device(h); s != RESIDUUM_STATUS_SUCCESS)
      return s;
    if ((role != RESIDUUM_ROLE_A && role != RESIDUUM_ROLE_B) || !valid(op) || rows < 1 ||
        cols < 1 || !X || ld < rows || !out)
      return bad(h, "invalid role, op, shape, leading dimension or NULL pointer");
    *out = nullptr;
    // Vectors are the rows of op(A) or the columns of op(B).
    const bool by_rows = (role == RESIDUUM_ROLE_A) == (op == RESIDUUM_OP_N);
    runtime::Prepared *p = nullptr;
    const int rc = runtime::prepare(h->rt, h->stream, internal(h->contract),
                                    runtime::Role(int(role)), op == RESIDUUM_OP_N ? 'N' : 'T',
                                    by_rows ? rows : cols, by_rows ? cols : rows, X, ld, &p);
    *out = reinterpret_cast<residuum_prepared>(p);
    if (M1Status(rc) == M1Status::NonFinite)
      return fail(h, RESIDUUM_STATUS_CONTRACT_UNSATISFIABLE, "the matrix contains Inf or NaN");
    if (M1Status(rc) == M1Status::PlanRejected)
      return fail(h, RESIDUUM_STATUS_CONTRACT_UNSATISFIABLE,
                  "the dynamic range is too wide to encode the matrix for this contract; "
                  "use it unprepared");
    return translate(h, rc);
  });
}
residuum_status residuum_prepared_validate(residuum_handle h, residuum_prepared p,
                                           int *unchanged) {
  return guarded(h, [&] {
    if (auto s = on_device(h); s != RESIDUUM_STATUS_SUCCESS)
      return s;
    if (!p || !unchanged)
      return bad(h, "NULL pointer");
    bool same = false;
    const int rc = runtime::prepared_validate(h->rt, h->stream, unwrap(p), &same);
    *unchanged = same;
    return translate(h, rc);
  });
}
residuum_status residuum_release(residuum_handle h, residuum_prepared p) {
  return guarded(h, [&] { return translate(h, runtime::release(unwrap(p))); });
}
residuum_status residuum_dgemm(residuum_handle h, residuum_op ta, residuum_op tb, int64_t m,
                               int64_t n, int64_t k, const double *alpha, const double *A,
                               int64_t lda, const double *B, int64_t ldb, const double *beta,
                               double *C, int64_t ldc) {
  return guarded(h, [&] {
    return dgemm(h, ta, tb, m, n, k, alpha, nullptr, A, lda, nullptr, B, ldb, beta, C, ldc);
  });
}
residuum_status residuum_dgemm_prepared(residuum_handle h, residuum_op ta, residuum_op tb,
                                        int64_t m, int64_t n, int64_t k, const double *alpha,
                                        residuum_prepared pa, const double *A, int64_t lda,
                                        residuum_prepared pb, const double *B, int64_t ldb,
                                        const double *beta, double *C, int64_t ldc) {
  return guarded(h, [&] {
    return dgemm(h, ta, tb, m, n, k, alpha, unwrap(pa), A, lda, unwrap(pb), B, ldb, beta, C,
                 ldc);
  });
}
residuum_status residuum_zgemm(residuum_handle h, residuum_op ta, residuum_op tb, int64_t m,
                               int64_t n, int64_t k, const residuum_complex *alpha,
                               const residuum_complex *A, int64_t lda, const residuum_complex *B,
                               int64_t ldb, const residuum_complex *beta, residuum_complex *C,
                               int64_t ldc) {
  return guarded(h, [&] {
    const auto real = [](const residuum_complex *z) { return reinterpret_cast<const double *>(z); };
    return zgemm(h, ta, tb, real(alpha), real(beta),
                 {'N', 'N', m, n, k, {}, real(A), lda, real(B), ldb, {},
                  reinterpret_cast<double *>(C), ldc});
  });
}
residuum_status residuum_dgemm_strided_batched(
    residuum_handle h, residuum_op ta, residuum_op tb, int64_t m, int64_t n, int64_t k,
    const double *alpha, const double *A, int64_t lda, int64_t stride_a, const double *B,
    int64_t ldb, int64_t stride_b, const double *beta, double *C, int64_t ldc,
    int64_t stride_c, int64_t batch) {
  return guarded(h, [&] {
    blas::BatchedArgs x{'N', 'N', m, n, k, 0, {A, stride_a}, lda, {B, stride_b}, ldb, 0,
                        {C, stride_c}, ldc, batch};
    return dgemm_batched(h, ta, tb, alpha, beta, x,
                         {0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 13, 14, 15, 17, 16});
  });
}
residuum_status residuum_dgemm_batched(residuum_handle h, residuum_op ta, residuum_op tb,
                                       int64_t m, int64_t n, int64_t k, const double *alpha,
                                       const double *const *A, int64_t lda,
                                       const double *const *B, int64_t ldb,
                                       const double *beta, double *const *C, int64_t ldc,
                                       int64_t batch) {
  return guarded(h, [&] {
    blas::BatchedArgs x{'N', 'N', m, n, k, 0, {nullptr, 0, A}, lda, {nullptr, 0, B}, ldb, 0,
                        {nullptr, 0, C}, ldc, batch};
    return dgemm_batched(h, ta, tb, alpha, beta, x,
                         {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 0});
  });
}
} // extern "C"
