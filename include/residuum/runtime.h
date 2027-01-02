#ifndef RESIDUUM_RUNTIME_H
#define RESIDUUM_RUNTIME_H
#include <residuum/contract.h>
#include <residuum/version.h>
#ifdef __cplusplus
extern "C" {
#endif

#if defined(__GNUC__)
#define RESIDUUM_API __attribute__((visibility("default")))
#else
#define RESIDUUM_API
#endif

/* The definition of the CUDA headers, so that they are not needed here. */
typedef struct CUstream_st *cudaStream_t;

typedef enum {
  RESIDUUM_STATUS_SUCCESS = 0,
  RESIDUUM_STATUS_NOT_INITIALIZED, /* the handle is NULL */
  RESIDUUM_STATUS_INVALID_VALUE,   /* see residuum_get_last_error */
  RESIDUUM_STATUS_ALLOC_FAILED,
  RESIDUUM_STATUS_ARCH_MISMATCH,   /* this GPU needs the native fallback, which is off */
  RESIDUUM_STATUS_EXECUTION_FAILED,
  RESIDUUM_STATUS_NOT_SUPPORTED,
  RESIDUUM_STATUS_CONTRACT_UNSATISFIABLE /* not provable, and the fallback is off */
} residuum_status;

/* One handle serves one device and must not be used by two threads at once. It may
 * be used with several streams. Different handles are independent. Every call needs
 * the device of the handle to be the current one. */
typedef struct residuum_context *residuum_handle;
/* A plan taken from an earlier call, for calls that never wait (residuum_set_plan). */
typedef struct residuum_plan_object *residuum_plan;
/* An operand that was scanned and encoded once (residuum_prepare). Handles of the same device
 * may share it, also from several threads at once. */
typedef struct residuum_prepared_object *residuum_prepared;

typedef enum { RESIDUUM_OP_N = 0, RESIDUUM_OP_T = 1, RESIDUUM_OP_C = 2 } residuum_op;
typedef enum { RESIDUUM_ROLE_A = 0, RESIDUUM_ROLE_B = 1 } residuum_role;
typedef enum {
  RESIDUUM_POINTER_MODE_HOST = 0,
  RESIDUUM_POINTER_MODE_DEVICE = 1
} residuum_pointer_mode;

RESIDUUM_API void residuum_get_version(int *major, int *minor, int *patch);
RESIDUUM_API const char *residuum_status_string(residuum_status status);

RESIDUUM_API residuum_status residuum_create(residuum_handle *h, int device);
/* Waits for the calls in flight. Prepared operands and plans are released
 * separately; graphs that captured calls of this handle must not run any more. */
RESIDUUM_API residuum_status residuum_destroy(residuum_handle h);
/* Defaults: stream 0, RESIDUUM_CONTRACT_INIT, host scalars, no fixed plan. */
RESIDUUM_API residuum_status residuum_set_stream(residuum_handle h, cudaStream_t s);
RESIDUUM_API residuum_status residuum_get_stream(residuum_handle h, cudaStream_t *s);
RESIDUUM_API residuum_status residuum_set_contract(residuum_handle h,
                                                   const residuum_contract *c);
/* c->struct_size must be set by the caller; so in every struct filled by the library. */
RESIDUUM_API residuum_status residuum_get_contract(residuum_handle h, residuum_contract *c);
/* Where alpha and beta live. DEVICE: they are read in stream order. */
RESIDUUM_API residuum_status residuum_set_pointer_mode(residuum_handle h,
                                                       residuum_pointer_mode m);
RESIDUUM_API residuum_status residuum_get_pointer_mode(residuum_handle h,
                                                       residuum_pointer_mode *m);
/* How much of the GPU a call takes at a time: memory and the length of a kernel. The result is
 * the same bit by bit. BALANCED: at most 8192 x 8192 elements of C at a time, and no Strassen.
 * BACKGROUND: at most 4096 x 4096 with 16384 terms, for a GPU that is shared, with a desktop for
 * example. Not followed by native fallbacks, batches, prepared operands, fixed plans, nor by
 * complex products that are computed in the 2M form. The default is PERFORMANCE. */
typedef enum {
  RESIDUUM_BUDGET_PERFORMANCE = 0,
  RESIDUUM_BUDGET_BALANCED = 1,
  RESIDUUM_BUDGET_BACKGROUND = 2
} residuum_budget;
RESIDUUM_API residuum_status residuum_set_budget(residuum_handle h, residuum_budget b);
RESIDUUM_API residuum_status residuum_get_budget(residuum_handle h, residuum_budget *b);
/* The status of the last failed call on this handle: the 1-based position of the bad
 * BLAS argument after the handle (0 if it is none of those) and a message that
 * stays valid until the next failure. Either pointer may be NULL. */
RESIDUUM_API residuum_status residuum_get_last_error(residuum_handle h, int *param_index,
                                                     const char **msg);

/* Reads a file of measured times (tools/autotune), with which small problems go to native
 * DGEMM because that is faster. Only calls with RESIDUUM_ACCURACY_NATIVE_COMPAT or
 * RESIDUUM_ACCURACY_NATIVE_LEVEL and allow_native_fallback are affected. NULL turns the rule
 * off, which is the default.
 * RESIDUUM_STATUS_NOT_SUPPORTED: the file was measured on another GPU model or with
 * another version of this library; the rule is then off. */
RESIDUUM_API residuum_status residuum_load_tuning(residuum_handle h, const char *path);

typedef enum {
  RESIDUUM_PATH_NONE = 0,
  RESIDUUM_PATH_TRIVIAL = 1,  /* empty, or beta * C only */
  RESIDUUM_PATH_EMULATED = 2, /* modular arithmetic, contract proved or, for
                                 RESIDUUM_ACCURACY_NATIVE_LEVEL, estimated */
  RESIDUUM_PATH_NATIVE = 3,   /* native DGEMM */
  RESIDUUM_PATH_FIXED = 4     /* fixed plan: residuum_get_diagnostics tells which */
} residuum_path;
typedef enum {
  RESIDUUM_REASON_NONE = 0,
  RESIDUUM_REASON_NON_FINITE = 1,
  RESIDUUM_REASON_NOT_PROVABLE = 2,
  RESIDUUM_REASON_WORKSPACE = 3,
  RESIDUUM_REASON_ARCH = 4,
  RESIDUUM_REASON_OTHER = 5,
  RESIDUUM_REASON_SMALL_PROBLEM = 6 /* native is faster, see residuum_load_tuning */
} residuum_reason;

typedef struct {
  size_t struct_size;
  int path;            /* residuum_path */
  int fallback_reason; /* residuum_reason, for PATH_NATIVE */
  int moduli;          /* the other fields: PATH_EMULATED and PATH_FIXED */
  int bits_a, bits_b;
  int64_t block_m, block_n, block_k;
  int strassen, outliers, windows; /* windows: number of |A||B| estimates */
  int prepared;                    /* bit 0: A, bit 1: B */
  size_t workspace_bytes;          /* of the plan */
  int64_t repaired; /* elements computed by dot products, the emulation being unproved */
  int64_t scaled_k; /* > 0: K was cut into panels with scales of their own, the shortest of this
                       length, but for the last one; moduli and bits are those of the panel that needs most */
} residuum_plan_info;
/* What the last call decided when it was enqueued; PATH_NONE if it failed. Never waits. */
RESIDUUM_API residuum_status residuum_get_plan_info(residuum_handle h,
                                                    residuum_plan_info *info);

typedef struct {
  size_t struct_size;
  int path, fallback_reason;
  int contract_proved; /* 1: proved for every element. 0: see contract_estimated */
  size_t workspace_bytes; /* with the staging buffers of a fixed plan */
  double scan_ms, sync_ms, bound_ms, encode_ms, multiply_ms, reconstruct_ms, native_ms,
      total_ms;
  int contract_estimated;  /* 1: RESIDUUM_ACCURACY_NATIVE_LEVEL by its sample, not proved. Both 0:
                              C holds the native result or, without fallback, was left unchanged */
  size_t statistics_bytes; /* device memory next to workspace_bytes, for the norms of rows and
                              columns; workspace_limit does not include it. The handle keeps both
                              for later calls */
} residuum_diagnostics;
/* PATH_NONE and zeros if the last call failed. Waits for that call, not for the stream or the device. Not
 * available for a call that was captured into a graph. */
RESIDUUM_API residuum_status residuum_get_diagnostics(residuum_handle h,
                                                      residuum_diagnostics *d);

/* Calls with a fixed plan never wait for the device: the plan of an earlier call with
 * the same shape is executed, and the device proves the contract for the new data.
 * If the proof fails, the native result is delivered. That result cannot be computed
 * on demand, so it is computed on EVERY call and dominates the time. With
 * allow_native_fallback = 0 the call is about as fast as an ordinary one; after a
 * failed proof C is unchanged and only residuum_get_diagnostics reports it.
 * An ordinary call waits once, after reading the operands.
 * RESIDUUM_STATUS_NOT_SUPPORTED: the last call proved or repaired single elements, or cut K into
 * panels (repaired, scaled_k of residuum_plan_info). Such a plan holds for its own data only. */
RESIDUUM_API residuum_status residuum_get_plan(residuum_handle h, residuum_plan *plan);
/* NULL returns to ordinary calls. The handle keeps its own copy. */
RESIDUUM_API residuum_status residuum_set_plan(residuum_handle h, residuum_plan plan);
RESIDUUM_API residuum_status residuum_plan_destroy(residuum_plan plan);
/* Graph capture: only calls with a fixed plan can be captured. Set the contract and
 * the plan, then call this once per captured call, before the capture begins. The
 * memory belongs to the graph until residuum_destroy. */
RESIDUUM_API residuum_status residuum_reserve(residuum_handle h);

/* Encodes the rows x cols matrix X (column-major, ld) for use as op(X) in the given
 * role. Waits once. The contract of the handle decides the precision, on the
 * assumption that the other operand is similar; if that turns out wrong, the product
 * is computed from X instead. X must stay allocated and unchanged. */
RESIDUUM_API residuum_status residuum_prepare(residuum_handle h, residuum_role role,
                                              residuum_op op, int64_t rows, int64_t cols,
                                              const double *X, int64_t ld,
                                              residuum_prepared *out);
/* Debugging aid: *unchanged = 0 if the statistics of X differ from those at the time
 * of residuum_prepare. 1 is no proof that the data are the same. */
RESIDUUM_API residuum_status residuum_prepared_validate(residuum_handle h,
                                                        residuum_prepared p, int *unchanged);
/* Waits for the last use. No other thread may be in a call that takes p. */
RESIDUUM_API residuum_status residuum_release(residuum_handle h, residuum_prepared p);

#ifdef __cplusplus
}
#endif
#endif
