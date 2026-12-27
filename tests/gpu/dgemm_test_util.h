#pragma once
// Shared helpers for the M2 DGEMM GPU tests (Task 16 / 17).
// Expected values are built independently of the GPU path: op(A), op(B) are
// materialized explicitly on the host, T comes from the CPU reference
// gemm_with_budget with the same (qA, qB), and the epilogue is applied with
// host std::fma / IEEE multiply in the locked order.
#include "arithmetic/reference/gemm_ref.h"
#include "arithmetic/rounding/epilogue.h"
#include "blas/gemm/dgemm.h"
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <random>
#include <vector>

using namespace residuum::arith;
using namespace residuum::blas;

#define REQUIRE(cond)                                                          \
  do {                                                                         \
    if (!(cond)) {                                                             \
      fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);          \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)

#define CUDA_OK(call)                                                          \
  do {                                                                         \
    cudaError_t err = (call);                                                  \
    if (err != cudaSuccess) {                                                  \
      fprintf(stderr, "CUDA FAIL %s:%d %s: %s\n", __FILE__, __LINE__, #call,   \
              cudaGetErrorString(err));                                        \
      exit(2);                                                                 \
    }                                                                          \
  } while (0)

constexpr uint64_t kCanary = 0x7ff4dead0000beefULL; // signalling-NaN pattern
constexpr uint64_t kQnan = 0x7ff8000000000000ULL;

inline bool is_nan_bits(uint64_t b) {
  return ((b >> 52) & 2047) == 2047 && (b & ((1ull << 52) - 1));
}

// Stored (lda-padded, column-major) matrix of rows x cols, padding = pad bits.
struct HostMat {
  int64_t rows = 0, cols = 0, ld = 0;
  std::vector<uint64_t> bits;
  HostMat() = default;
  HostMat(int64_t r, int64_t c, int64_t l, uint64_t pad)
      : rows(r), cols(c), ld(l), bits(size_t(l) * size_t(c > 0 ? c : 1), pad) {}
  double get(int64_t i, int64_t j) const {
    return std::bit_cast<double>(bits[size_t(i + j * ld)]);
  }
  void set(int64_t i, int64_t j, double v) {
    bits[size_t(i + j * ld)] = std::bit_cast<uint64_t>(v);
  }
};

enum class Dist { Uniform, Phi4 };

inline void fill(HostMat &x, Dist d, std::mt19937_64 &rng) {
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  std::normal_distribution<double> nd(0.0, 1.0);
  for (int64_t j = 0; j < x.cols; ++j)
    for (int64_t i = 0; i < x.rows; ++i)
      x.set(i, j, d == Dist::Uniform ? u(rng)
                                     : (u(rng) * 0.5) * std::exp(4.0 * nd(rng)));
}

// Dense column-major op(X) (rows_op x cols_op) from the stored matrix.
inline std::vector<double> materialize(const HostMat &x, bool trans) {
  int64_t r = trans ? x.cols : x.rows, c = trans ? x.rows : x.cols;
  std::vector<double> out(size_t(r * c));
  for (int64_t j = 0; j < c; ++j)
    for (int64_t i = 0; i < r; ++i)
      out[size_t(i + j * r)] = trans ? x.get(j, i) : x.get(i, j);
  return out;
}

// Stored matrix whose op() equals the dense column-major r x c matrix x.
inline HostMat store(const std::vector<double> &x, int64_t r, int64_t c,
                     bool trans, int64_t extra) {
  HostMat h(trans ? c : r, trans ? r : c, (trans ? c : r) + extra, kQnan);
  for (int64_t j = 0; j < c; ++j)
    for (int64_t i = 0; i < r; ++i)
      trans ? h.set(j, i, x[size_t(i + j * r)]) : h.set(i, j, x[size_t(i + j * r)]);
  return h;
}

inline bool op_is_t(char op) { return op != 'N' && op != 'n'; }

// Expected full C buffer (padding included) after dgemm, or the unchanged
// buffer if expect_ok is false.
inline std::vector<uint64_t> expected_c(const DgemmPlan &plan, char ta, char tb,
                                        int64_t m, int64_t n, int64_t k,
                                        double alpha, const HostMat &A,
                                        const HostMat &B, double beta,
                                        const HostMat &C0) {
  std::vector<uint64_t> out = C0.bits;
  if (m == 0 || n == 0 || ((alpha == 0.0 || k == 0) && beta == 1.0))
    return out;
  if (alpha == 0.0 || k == 0) {
    for (int64_t j = 0; j < n; ++j)
      for (int64_t i = 0; i < m; ++i) {
        uint64_t &d = out[size_t(i + j * C0.ld)];
        d = beta == 0.0 ? 0
                        : std::bit_cast<uint64_t>(beta * std::bit_cast<double>(d));
      }
    return out;
  }
  const auto &t = *find_basis(plan.s);
  BitBudget q = (plan.qa > 0 && plan.qb > 0) ? BitBudget{plan.qa, plan.qb, true}
                                             : plan_bits(t, k);
  std::vector<double> opA = materialize(A, op_is_t(ta));
  std::vector<double> opB = materialize(B, op_is_t(tb));
  std::vector<uint64_t> T(size_t(m * n));
  REQUIRE(gemm_with_budget(q, t, m, n, k, opA.data(), m, opB.data(), k,
                           T.data(), m) == RefStatus::Ok);
  Epilogue e = make_epilogue(alpha, beta);
  for (int64_t j = 0; j < n; ++j)
    for (int64_t i = 0; i < m; ++i) {
      uint64_t &d = out[size_t(i + j * C0.ld)];
      d = epilogue_apply_host(e, T[size_t(i + j * m)], d);
    }
  return out;
}

struct DevBuf {
  double *base = nullptr;
  double *ptr = nullptr; // base + offset elements
  size_t elems = 0;
  DevBuf(const std::vector<uint64_t> &h, int offset) : elems(h.size()) {
    CUDA_OK(cudaMalloc(&base, (h.size() + size_t(offset)) * sizeof(double) + 8));
    ptr = base + offset;
    CUDA_OK(cudaMemcpy(ptr, h.data(), h.size() * sizeof(uint64_t),
                       cudaMemcpyHostToDevice));
  }
  std::vector<uint64_t> read() const {
    std::vector<uint64_t> h(elems);
    CUDA_OK(cudaMemcpy(h.data(), ptr, elems * sizeof(uint64_t),
                       cudaMemcpyDeviceToHost));
    return h;
  }
  ~DevBuf() { cudaFree(base); }
};

// Compares bit patterns; when both are NaN only "is NaN" is required.
inline void compare_c(const std::vector<uint64_t> &got,
                      const std::vector<uint64_t> &want, const char *what,
                      long long m, long long n, long long k) {
  REQUIRE(got.size() == want.size());
  for (size_t i = 0; i < got.size(); ++i) {
    if (got[i] == want[i] || (is_nan_bits(got[i]) && is_nan_bits(want[i])))
      continue;
    fprintf(stderr, "MISMATCH %s (%lld,%lld,%lld) idx=%zu got=%016llx want=%016llx\n",
            what, m, n, k, i, (unsigned long long)got[i],
            (unsigned long long)want[i]);
    exit(1);
  }
}

// Runs one dgemm call with device copies (optional 1-element pointer offsets)
// and checks the full C buffer against expected_c. Returns the status.
inline int run_and_check(const DgemmPlan &plan, char ta, char tb, int64_t m,
                         int64_t n, int64_t k, double alpha, const HostMat &A,
                         const HostMat &B, double beta, const HostMat &C0,
                         int offset = 0, const char *what = "",
                         DgemmDiag *diag_out = nullptr) {
  DevBuf dA(A.bits, offset), dB(B.bits, offset), dC(C0.bits, offset);
  DgemmDiag diag{};
  int rc = dgemm(nullptr, plan, ta, tb, m, n, k, alpha, dA.ptr, A.ld, dB.ptr,
                 B.ld, beta, dC.ptr, C0.ld, &diag);
  CUDA_OK(cudaDeviceSynchronize());
  if (diag_out)
    *diag_out = diag;
  if (rc != int(M1Status::Ok)) {
    compare_c(dC.read(), C0.bits, what, m, n, k); // failure never commits
    return rc;
  }
  compare_c(dC.read(), expected_c(plan, ta, tb, m, n, k, alpha, A, B, beta, C0),
            what, m, n, k);
  return rc;
}

// The code paths of dgemm with a fixed basis.
struct PathCase {
  const char *name;
  M1Variant variant;
  int strassen;
  int panel_k;
  DgemmPlan plan(int s = 16) const {
    DgemmPlan p{variant, s, 0, 0};
    p.strassen = strassen;
    p.panel_k = panel_k;
    return p;
  }
};
static const PathCase kPaths[] = {{"V0", M1Variant::V0, 0, 0},
                                  {"V1", M1Variant::V1, 0, 0},
                                  {"Strassen", M1Variant::V0, 1, 0},
                                  {"K panels", M1Variant::V0, 0, 128}};
