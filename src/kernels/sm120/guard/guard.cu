#include "guard.h"
#include "arithmetic/rns/residue.h"
#include "dispatcher/planner/contract_check.h"
namespace residuum::sm120 {
namespace {
constexpr int kThreads = 256;
struct Check {
  Contract contract;
  int64_t k, sum_length;
  int qa, qb, outliers, s, cs_scaling;
  uint32_t windows;
};
__global__ void check_kernel(Check x, const dispatch::ProblemStats *__restrict__ st,
                             int *__restrict__ ok) {
  const dispatch::ProblemStats p = *st;
  if (x.cs_scaling) {
    const bool zero = !p.a.nonzero || !p.b.nonzero;
    const bool cs_ok = !p.a.nonfinite && !p.b.nonfinite &&
                       (zero || (p.sample.cs_valid && p.sample.pairs && !p.sample.unresolved &&
                                 double(p.sample.cs_a[x.s]) + double(p.sample.cs_b[x.s]) <= 1.0));
    *ok = cs_ok ? (zero ? 1 : 2) : 0;
    return;
  }
  *ok = !p.a.nonfinite && !p.b.nonfinite && p.split.outliers == x.outliers &&
        p.product.windows == x.windows &&
        dispatch::sum_length(p, x.k, x.qa, x.qb) <= x.sum_length &&
        dispatch::contract_check(x.contract, p, x.k, x.qa, x.qb);
  if (*ok && x.contract.accuracy == Accuracy::NativeLevel) {
    x.contract.accuracy = Accuracy::NativeCompat;
    if (!dispatch::contract_check(x.contract, p, x.k, x.qa, x.qb))
      *ok = 2;
  }
}
__device__ arith::Epilogue epilogue_of(const Scalars &x) {
  return x.alpha_at ? arith::make_epilogue(*x.alpha_at, *x.beta_at)
                    : arith::make_epilogue(x.alpha, x.beta);
}
enum class View { Commit, Save, Scale };
template <View V>
__global__ void view_kernel(int64_t m, int64_t n, const int *__restrict__ ok,
                            const uint64_t *__restrict__ T,
                            const uint64_t *__restrict__ other, Scalars x, uint64_t *C,
                            int64_t ldc, uint64_t *__restrict__ Y) {
  const int64_t i = int64_t(blockIdx.x) * kThreads + threadIdx.x;
  if (i >= m)
    return;
  const arith::Epilogue e = epilogue_of(x);
  if constexpr (V == View::Save)
    if (e.beta == 0)
      return;
  const bool good = V == View::Commit && *ok;
  if (V == View::Commit && !good && !other)
    return;
  for (int64_t j = blockIdx.y; j < n; j += gridDim.y) {
    uint64_t *dst = C + i + j * ldc;
    if constexpr (V == View::Save) {
      Y[i + j * m] = *dst;
    } else if constexpr (V == View::Scale) {
      *dst = e.beta == 0 ? 0
                         : uint64_t(__double_as_longlong(__dmul_rn(
                               e.beta, __longlong_as_double((long long)(*dst)))));
    } else if (!good) {
      *dst = other[i + j * m];
    } else {
      const uint64_t t = T[i + j * m];
      *dst = e.mode == 0   ? t
             : e.mode == 1 ? arith::epilogue_apply<1>(e, t, 0)
                           : arith::epilogue_apply<2>(e, t, *dst);
    }
  }
}
__global__ void add_kernel(basis::Table t, int64_t plane, const uint8_t *__restrict__ X,
                           uint8_t *__restrict__ R) {
  const int l = blockIdx.y;
  const uint32_t p = t.moduli[l];
  X += l * plane;
  R += l * plane;
  for (int64_t e = int64_t(blockIdx.x) * kThreads + threadIdx.x; e < plane;
       e += int64_t(gridDim.x) * kThreads)
    R[e] = uint8_t(arith::addmod(R[e], X[e], p));
}
int launched() { return cudaGetLastError() == cudaSuccess ? 0 : 2; }
template <View V>
int view(cudaStream_t s, int64_t m, int64_t n, const int *ok, const double *T,
         const double *other, const Scalars &x, const double *C, int64_t ldc, double *Y) {
  if (m < 1 || n < 1 || m > INT32_MAX || ldc < m || !C || !x.alpha_at != !x.beta_at)
    return 1;
  view_kernel<V><<<dim3(unsigned((m + kThreads - 1) / kThreads),
                        unsigned(n < 65535 ? n : 65535)),
                   kThreads, 0, s>>>(
      m, n, ok, reinterpret_cast<const uint64_t *>(T),
      reinterpret_cast<const uint64_t *>(other), x,
      reinterpret_cast<uint64_t *>(const_cast<double *>(C)), ldc,
      reinterpret_cast<uint64_t *>(Y));
  return launched();
}
} // namespace

int guard_check(cudaStream_t s, const dispatch::KernelPlan &p, const Contract &c,
                int64_t k, const dispatch::ProblemStats *stats, int *ok) {
  if (!stats || !ok)
    return 1;
  check_kernel<<<1, 1, 0, s>>>(
      Check{c, k, p.sum_length, p.qa, p.qb, p.outliers, p.basis_s, p.cs_scaling, p.windows}, stats, ok);
  return launched();
}
int guard_commit(cudaStream_t s, int64_t m, int64_t n, const int *ok, const double *T,
                 const double *other, const Scalars &x, double *C, int64_t ldc) {
  return ok && T ? view<View::Commit>(s, m, n, ok, T, other, x, C, ldc, nullptr) : 1;
}
int save_view(cudaStream_t s, int64_t m, int64_t n, const double *C, int64_t ldc,
              const Scalars &x, double *Y) {
  return Y ? view<View::Save>(s, m, n, nullptr, nullptr, nullptr, x, C, ldc, Y) : 1;
}
int scale_view(cudaStream_t s, int64_t m, int64_t n, const Scalars &x, double *C,
               int64_t ldc) {
  return view<View::Scale>(s, m, n, nullptr, nullptr, nullptr, x, C, ldc, nullptr);
}
int add_residues(cudaStream_t s, const basis::Table &t, int64_t plane, const uint8_t *X,
                 uint8_t *R) {
  if (plane < 1 || !X || !R)
    return 1;
  const int64_t blocks = (plane + kThreads - 1) / kThreads;
  add_kernel<<<dim3(unsigned(blocks < (1 << 20) ? blocks : (1 << 20)), unsigned(t.s)),
               kThreads, 0, s>>>(t, plane, X, R);
  return launched();
}
} // namespace residuum::sm120
