#include "repair.h"
#include "dispatcher/planner/contract_check.h"
namespace residuum::sm120::repair {
namespace {
using namespace residuum::dispatch;
constexpr int kThreads = 256, kEach = 64; // elements per thread and block

struct Pairs { // everything pair_holds needs
  int64_t m, n, k;
  ProductCodes g;
  const VecNorm *a, *b;
  int shift;
  SplitStats split;
  __device__ bool holds(int64_t i, int64_t j, int qa, int qb) const {
    return pair_holds(a[i], b[j], g.codes[i + j * g.stride], shift, k, split.outliers, qa, qb);
  }
};
struct Budgets {
  int count;
  RepairBudget q[kMaxBudgets];
};
__global__ void count_kernel(Pairs p, Budgets t, Counts *out) {
  __shared__ unsigned bins[kMaxBudgets + 2]; // first budget that holds; then hopeless
  const int tid = threadIdx.x;
  if (tid < kMaxBudgets + 2)
    bins[tid] = 0;
  __syncthreads();
  const int64_t total = p.m * p.n, start = int64_t(blockIdx.x) * kThreads * kEach + tid;
  int64_t j = start / p.m, i = start - j * p.m;
  for (int u = 0; u < kEach && start + int64_t(u) * kThreads < total; ++u) {
    int lo = 0, hi = t.count; // holds from hi on
    // Most elements are proved by some budget in the middle; more bits never hurt.
    while (lo < hi) {
      const int mid = (lo + hi) / 2;
      if (p.holds(i, j, t.q[mid].qa, t.q[mid].qb))
        hi = mid;
      else
        lo = mid + 1;
    }
    if (hi)
      atomicAdd(&bins[hi], 1u);
    if (hi && !pair_repairable(p.a[i], p.b[j], p.k, p.split))
      atomicMax(&bins[kMaxBudgets + 1], unsigned(hi));
    for (i += kThreads; i >= p.m; i -= p.m)
      ++j;
  }
  __syncthreads();
  // hopeless keeps the largest number of budgets that fail on such an element.
  if (!tid && bins[kMaxBudgets + 1])
    atomicMax(reinterpret_cast<unsigned long long *>(&out->hopeless),
              static_cast<unsigned long long>(bins[kMaxBudgets + 1]));
  if (tid && tid <= t.count && bins[tid])
    atomicAdd(reinterpret_cast<unsigned long long *>(&out->failing[tid - 1]),
              static_cast<unsigned long long>(bins[tid]));
}
// failing[i] so far counts the elements for which budget i is the last that fails.
__global__ void sum_kernel(int count, Counts *out) {
  for (int i = count - 1; i > 0; --i)
    out->failing[i - 1] += out->failing[i];
}
__global__ void collect_kernel(Pairs p, int qa, int qb, int64_t capacity, uint64_t *found,
                               Element *list) {
  const int64_t total = p.m * p.n, start = int64_t(blockIdx.x) * kThreads * kEach + threadIdx.x;
  int64_t j = start / p.m, i = start - j * p.m;
  for (int u = 0; u < kEach && start + int64_t(u) * kThreads < total; ++u) {
    if (!p.holds(i, j, qa, qb)) {
      const uint64_t slot = atomicAdd(reinterpret_cast<unsigned long long *>(found), 1ull);
      if (slot < uint64_t(capacity))
        list[slot].at = i + j * p.m;
    }
    for (i += kThreads; i >= p.m; i -= p.m)
      ++j;
  }
}
// sum + error = a + b exactly. Intrinsics, because the compiler fuses x * y + z otherwise.
__device__ __forceinline__ double two_sum(double a, double b, double *error) {
  const double s = __dadd_rn(a, b), t = __dsub_rn(s, a);
  *error = __dadd_rn(__dsub_rn(a, __dsub_rn(s, t)), __dsub_rn(b, t));
  return s;
}
// Ogita, Rump, Oishi: Dot2. |result - x y| <= u |x y| + gamma_K^2 |x| |y|, which is below
// what the contract allows for the element. A block is one element.
template <int Mode>
__global__ void compute_kernel(int ta, int tb, int64_t m, int64_t k, const double *__restrict__ A,
                               int64_t lda, const double *__restrict__ B, int64_t ldb,
                               const double *__restrict__ C, int64_t ldc, arith::Epilogue epi,
                               Element *list) {
  __shared__ double part[2][kThreads];
  const int tid = threadIdx.x;
  const int64_t at = list[blockIdx.x].at, j = at / m, i = at - j * m;
  double sum = 0, low = 0;
  for (int64_t h = tid; h < k; h += kThreads) {
    const double x = A[ta ? h + i * lda : i + h * lda], y = B[tb ? j + h * ldb : h + j * ldb];
    const double p = __dmul_rn(x, y), e = __fma_rn(x, y, -p);
    double r;
    sum = two_sum(sum, p, &r);
    low = __dadd_rn(low, __dadd_rn(r, e));
  }
  part[0][tid] = sum, part[1][tid] = low;
  __syncthreads();
  if (tid)
    return;
  for (int t = 1; t < kThreads; ++t) {
    double r;
    sum = two_sum(sum, part[0][t], &r);
    low = __dadd_rn(low, __dadd_rn(r, part[1][t]));
  }
  const uint64_t old = Mode == 2 ? uint64_t(__double_as_longlong(C[i + j * ldc])) : 0;
  const double value = __dadd_rn(sum, low);
  list[blockIdx.x].value = __longlong_as_double(static_cast<long long>(
      arith::epilogue_apply<Mode>(epi, uint64_t(__double_as_longlong(value)), old)));
}
__global__ void commit_kernel(int64_t m, int64_t count, const Element *list, double *C, int64_t ldc) {
  const int64_t e = int64_t(blockIdx.x) * kThreads + threadIdx.x;
  if (e >= count)
    return;
  const Element x = list[e];
  const int64_t j = x.at / m;
  C[x.at - j * m + j * ldc] = x.value;
}
bool pair_blocks(int64_t m, int64_t n, unsigned *out) {
  const int64_t g = (m * n + kThreads * kEach - 1) / (kThreads * kEach);
  *out = unsigned(g);
  return m > 0 && n > 0 && g <= INT32_MAX;
}
int launched() { return cudaGetLastError() == cudaSuccess ? 0 : 2; }
} // namespace

int count(cudaStream_t s, int64_t m, int64_t n, int64_t k, const ProductCodes &g,
          const VecNorm *norm_a, const VecNorm *norm_b, int shift, const SplitStats &split,
          const RepairBudget *budgets, int number, Counts *out) {
  unsigned grid;
  if (!pair_blocks(m, n, &grid) || number < 1 || number > kMaxBudgets)
    return 1;
  Budgets t{number, {}};
  for (int i = 0; i < number; ++i)
    t.q[i] = budgets[i];
  if (cudaMemsetAsync(out, 0, sizeof(*out), s))
    return 2;
  count_kernel<<<grid, kThreads, 0, s>>>(Pairs{m, n, k, g, norm_a, norm_b, shift, split}, t, out);
  sum_kernel<<<1, 1, 0, s>>>(number, out);
  return launched();
}
int collect(cudaStream_t s, int64_t m, int64_t n, int64_t k, const ProductCodes &g,
            const VecNorm *norm_a, const VecNorm *norm_b, int shift, const SplitStats &split, int qa,
            int qb, int64_t capacity, uint64_t *found, Element *list) {
  unsigned grid;
  if (!pair_blocks(m, n, &grid) || cudaMemsetAsync(found, 0, sizeof(*found), s))
    return 1;
  collect_kernel<<<grid, kThreads, 0, s>>>(Pairs{m, n, k, g, norm_a, norm_b, shift, split}, qa, qb,
                                           capacity, found, list);
  return launched();
}
int compute(cudaStream_t s, int ta, int tb, int64_t m, int64_t n, int64_t k, const double *A,
            int64_t lda, const double *B, int64_t ldb, const double *C, int64_t ldc,
            const arith::Epilogue &epi, int64_t count, Element *list) {
  if (count < 1 || count > INT32_MAX || m < 1 || n < 1 || k < 1)
    return 1;
  auto go = [&](auto kernel) {
    kernel<<<unsigned(count), kThreads, 0, s>>>(ta, tb, m, k, A, lda, B, ldb, C, ldc, epi, list);
    return launched();
  };
  return epi.mode == 0   ? go(compute_kernel<0>)
         : epi.mode == 1 ? go(compute_kernel<1>)
                         : go(compute_kernel<2>);
}
int commit(cudaStream_t s, int64_t m, int64_t count, const Element *list, double *C, int64_t ldc) {
  if (count < 1 || count > INT32_MAX)
    return 1;
  commit_kernel<<<unsigned((count + kThreads - 1) / kThreads), kThreads, 0, s>>>(m, count, list, C, ldc);
  return launched();
}
} // namespace residuum::sm120::repair
