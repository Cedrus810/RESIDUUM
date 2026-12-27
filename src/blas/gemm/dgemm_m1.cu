#include "dgemm_m1.h"
#include "arithmetic/bounds/certify.h"
#include "arithmetic/bounds/plan_bits.h"
#include "kernels/sm120/crt_fused/fused_v1.h"
#include "kernels/sm120/crt_v0/crt_pack.h"
#include "kernels/sm120/encode/encode.h"
#include <algorithm>
#include <cstring>

namespace residuum::blas {
namespace {

using namespace residuum::arith;
using namespace residuum::sm120;

static size_t align256(size_t x) { return (x + 255) & ~size_t(255); }

struct EventTimer {
  cudaEvent_t a = nullptr, b = nullptr;
  bool active = false;
  EventTimer(bool enable) : active(enable) {
    if (active) {
      cudaEventCreate(&a);
      cudaEventCreate(&b);
    }
  }
  ~EventTimer() {
    if (active) {
      cudaEventDestroy(a);
      cudaEventDestroy(b);
    }
  }
  void begin(cudaStream_t s) {
    if (active)
      cudaEventRecord(a, s);
  }
  float end(cudaStream_t s) {
    if (!active)
      return 0.0f;
    cudaEventRecord(b, s);
    cudaEventSynchronize(b);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, a, b);
    return ms;
  }
};

} // namespace

M1Workspace::~M1Workspace() {
  if (ptr)
    cudaFree(ptr);
  if (head)
    cudaFree(head);
}

static int grow(void *&ptr, size_t &capacity, size_t bytes) {
  if (bytes <= capacity)
    return 0;
  if (ptr) {
    cudaFree(ptr);
    ptr = nullptr;
    capacity = 0;
  }
  size_t free_mem = 0, total_mem = 0;
  if (cudaMemGetInfo(&free_mem, &total_mem) == cudaSuccess && bytes > free_mem)
    return int(M1Status::AllocFailed);
  if (cudaMalloc(&ptr, bytes) != cudaSuccess)
    return int(M1Status::AllocFailed);
  capacity = bytes;
  return 0;
}

static int grow(M1Workspace &w, void *&ptr, size_t &capacity, size_t bytes) {
  if (bytes <= capacity)
    return 0;
  if (w.frozen)
    return int(M1Status::AllocFailed);
  int rc = grow(ptr, capacity, bytes);
  if (rc && w.reclaim) {
    w.reclaim();
    rc = grow(ptr, capacity, bytes);
  }
  return rc;
}
int M1Workspace::ensure(size_t bytes) { return grow(*this, ptr, capacity, bytes); }
int M1Workspace::ensure_head(size_t bytes) {
  return grow(*this, head, head_capacity, bytes);
}

int dgemm_m1(cudaStream_t s, const M1Plan &plan, int64_t m, int64_t n,
             int64_t k, const double *A, int64_t lda, const double *B,
             int64_t ldb, double *C, int64_t ldc, M1Diag *diag,
             M1Workspace *ws) {
  if (plan.variant != M1Variant::V0 && plan.variant != M1Variant::V1)
    return int(M1Status::NotSupported);
  if (m <= 0 || n <= 0 || k <= 0 || lda < m || ldb < k || ldc < m || !A || !B ||
      !C)
    return int(M1Status::InvalidValue);

  const basis::Table *t = find_basis(plan.s);
  if (!t)
    return int(M1Status::InvalidValue);

  BitBudget q;
  if (plan.qa > 0 && plan.qb > 0) {
    q = {plan.qa, plan.qb, plan.qa <= 127 && plan.qb <= 127};
  } else {
    q = plan_bits(*t, k);
  }
  if (!q.ok)
    return int(M1Status::PlanRejected);

  M1Diag local_diag{};
  local_diag.qa = q.qa;
  local_diag.qb = q.qb;

  bool is_v1 = (plan.variant == M1Variant::V1);
  bool use_tn = is_v1 || (plan.cfg.tile_m == 128 && plan.cfg.tile_n == 128);

  size_t off = 0;
  auto bump = [&](size_t bytes) {
    size_t cur = off;
    off += align256(bytes);
    return cur;
  };
  size_t off_a = bump(size_t(m) * sizeof(int32_t));
  size_t off_b = bump(size_t(n) * sizeof(int32_t));
  size_t off_exa = bump(size_t(m));
  size_t off_exb = bump(size_t(n));
  size_t off_u = bump(4 * sizeof(uint32_t));
  size_t off_v = bump(4 * sizeof(uint32_t));
  size_t off_fa = bump(sizeof(uint32_t));
  size_t off_fb = bump(sizeof(uint32_t));
  size_t xr_bytes = size_t(t->s) * size_t(m) * size_t(k);
  size_t yr_bytes = size_t(t->s) * size_t(k) * size_t(n);
  size_t r_bytes = is_v1 ? 0 : size_t(t->s) * size_t(m) * size_t(n);
  size_t off_xr = bump(xr_bytes);
  size_t off_yr = bump(yr_bytes);
  size_t off_R = r_bytes ? bump(r_bytes) : 0;
  local_diag.workspace_bytes = off;

  M1Workspace temp_ws;
  M1Workspace *active_ws = ws ? ws : &temp_ws;
  if (active_ws->ensure(off) != 0)
    return int(M1Status::AllocFailed);

  auto *base = static_cast<uint8_t *>(active_ws->ptr);
  auto *d_a = reinterpret_cast<int32_t *>(base + off_a);
  auto *d_b = reinterpret_cast<int32_t *>(base + off_b);
  auto *d_exa = base + off_exa;
  auto *d_exb = base + off_exb;
  auto *d_u = reinterpret_cast<uint32_t *>(base + off_u);
  auto *d_v = reinterpret_cast<uint32_t *>(base + off_v);
  auto *d_fa = reinterpret_cast<uint32_t *>(base + off_fa);
  auto *d_fb = reinterpret_cast<uint32_t *>(base + off_fb);
  auto *d_xr = reinterpret_cast<int8_t *>(base + off_xr);
  auto *d_yr = reinterpret_cast<int8_t *>(base + off_yr);
  auto *d_R = r_bytes ? (base + off_R) : nullptr;

  EventTimer timer(diag != nullptr);
  EventTimer total_timer(diag != nullptr);
  total_timer.begin(s);

  // 1. Scan A & B
  timer.begin(s);
  if (scan_matrix(s, 0, m, k, A, lda, q.qa, {d_a, d_exa, d_u, d_fa}) != 0 ||
      scan_matrix(s, 1, k, n, B, ldb, q.qb, {d_b, d_exb, d_v, d_fb}) != 0)
    return int(M1Status::ExecutionFailed);
  local_diag.scan_ms = timer.end(s);

  // 2. Host sync for L4 certification & non-finite check (C untouched on fail)
  timer.begin(s);
  uint32_t hu[4]{}, hv[4]{}, hfa = 0, hfb = 0;
  if (cudaMemcpyAsync(hu, d_u, sizeof(hu), cudaMemcpyDeviceToHost, s) !=
          cudaSuccess ||
      cudaMemcpyAsync(hv, d_v, sizeof(hv), cudaMemcpyDeviceToHost, s) !=
          cudaSuccess ||
      cudaMemcpyAsync(&hfa, d_fa, sizeof(hfa), cudaMemcpyDeviceToHost, s) !=
          cudaSuccess ||
      cudaMemcpyAsync(&hfb, d_fb, sizeof(hfb), cudaMemcpyDeviceToHost, s) !=
          cudaSuccess ||
      cudaStreamSynchronize(s) != cudaSuccess)
    return int(M1Status::ExecutionFailed);
  local_diag.sync_ms = timer.end(s);

  if (hfa || hfb)
    return int(M1Status::NonFinite);

  int k_align = plan.cfg.tile_k > 0 ? plan.cfg.tile_k : 64;
  Certificate cert = certify(*t, k, hu, hv, 4, k_align);
  local_diag.u_bits = cert.u_bits;
  local_diag.v_bits = cert.v_bits;
  std::memcpy(local_diag.chunk, cert.chunk, sizeof(local_diag.chunk));
  if (!cert.unique_crt)
    return int(M1Status::PlanRejected);

  // 3. Encode A & B (K-major A when using modgemm_tn or V1)
  timer.begin(s);
  int enc_a_rc = use_tn
                     ? encode_matrix_a_rowmajor(s, *t, m, k, A, lda, d_a, d_xr)
                     : encode_matrix(s, 0, *t, m, k, A, lda, d_a, d_xr);
  if (enc_a_rc != 0 ||
      encode_matrix(s, 1, *t, k, n, B, ldb, d_b, d_yr) != 0)
    return int(M1Status::ExecutionFailed);
  local_diag.encode_ms = timer.end(s);

  if (is_v1) {
    // 4+5. V1 fused CRT-E + RNE pack (zero global residue traffic)
    timer.begin(s);
    FusedConfig fcfg{64, 32, 64, 3, {}};
    std::memcpy(fcfg.chunk, cert.chunk, sizeof(fcfg.chunk));
    if (fused_v1(s, fcfg, *t, m, n, k, d_xr, d_yr, d_a, d_b, C, ldc) != 0)
      return int(M1Status::ExecutionFailed);
    local_diag.modgemm_ms = timer.end(s);
    local_diag.crt_pack_ms = 0.0f;
  } else {
    // 4. Batched 3D-grid multi-modulus INT8 MMA GEMM (or per-modulus fallback)
    timer.begin(s);
    if (use_tn && plan.launch == 1) {
      for (int l = 0; l < t->s; ++l) {
        ModGemmConfig cfg = plan.cfg;
        cfg.chunk = cert.chunk[l];
        if (modgemm_tn(s, cfg, t->moduli[l], m, n, k, d_xr + int64_t(l) * m * k,
                       d_yr + int64_t(l) * k * n, d_R + int64_t(l) * m * n,
                       m) != 0)
          return int(M1Status::ExecutionFailed);
      }
    } else if (use_tn) {
      if (modgemm_tn_batched(s, t->s, t->moduli, cert.chunk, m, n, k, d_xr,
                             d_yr, d_R, m) != 0)
        return int(M1Status::ExecutionFailed);
    } else {
      ModGemmConfig cfg = plan.cfg;
      for (int l = 0; l < t->s; ++l) {
        cfg.chunk = cert.chunk[l];
        const int8_t *Ap = d_xr + int64_t(l) * m * k;
        const int8_t *Bp = d_yr + int64_t(l) * k * n;
        uint8_t *Rp = d_R + int64_t(l) * m * n;
        if (modgemm(s, cfg, t->moduli[l], m, n, k, Ap, Bp, Rp, m) != 0)
          return int(M1Status::ExecutionFailed);
      }
    }
    local_diag.modgemm_ms = timer.end(s);

    // 5. CRT-E + RNE pack -> C
    timer.begin(s);
    if (crt_pack(s, *t, m, n, d_R, d_a, d_b, C, ldc) != 0)
      return int(M1Status::ExecutionFailed);
    local_diag.crt_pack_ms = timer.end(s);
  }
  local_diag.total_ms = total_timer.end(s);

  if (cudaStreamSynchronize(s) != cudaSuccess)
    return int(M1Status::ExecutionFailed);
  if (diag)
    *diag = local_diag;
  return int(M1Status::Ok);
}

} // namespace residuum::blas
