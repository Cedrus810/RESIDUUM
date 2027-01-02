#pragma once
// Rule-based planner for the RNS path (B-book Task 18). Pure host functions.
#include "arithmetic/rns/basis.h"
#include "blas/gemm/layout.h"
#include "dispatcher/features/stats.h"
#include "kernels/common/device_caps.h"
#include "dispatcher/planner/contract.h"
#include <map>
#include <memory>
#include <tuple>
#include <utility>
namespace residuum::dispatch {

enum class Scheme : int32_t { ModularCRT = 0, FixedSlice = 1, Native = 2 };
enum class RejectReason : int32_t {
  None = 0,
  NonFinite,
  PBasisExhausted,     // no basis s <= 24 proves the contract
  ContractNotProvable, // reserved for backends without a basis search
  Workspace,
  UnsupportedArch,
  SmallProblem, // native is faster (tuning.h); decided by the drivers, not here
};

struct ProblemDesc { // op(A) is m x k, op(B) is k x n; all >= 1
  int64_t m, n, k;
  int32_t trans_a, trans_b; // 0 or 1
};

struct KernelPlan {
  Scheme scheme;
  int32_t arch; // 120 = SM12.0
  int32_t basis_s;
  int32_t tile_m, tile_n, tile_k, stages, modulus_group;
  int32_t qa, qb;
  int64_t sum_length; // the basis recovers sums up to sum_length 2^(qa + qb). K: any input;
                      // less: only inputs with sum_length(statistics) <= this
  int32_t chunk[basis::kMaxModuli];
  int32_t variant; // blas::M1Variant: 0 = V0, 1 = V1
  int64_t block_m, block_n; // C is computed in blocks of this size
  int64_t block_k; // K is encoded in panels of this size; < k: residues add up
  int32_t strassen; // 1 = one Strassen level (whole problem, V0, no outliers), modulus_group
                    // moduli at a time
  int32_t outliers; // removed per row / column at most (ADR-0012), 0 = none
  uint32_t windows; // |A||B| windows the proof used (ProductStats::windows)
  int32_t prepared; // bit 0 / 1: op(A) / op(B) comes from a PreparedMatrix
  int32_t pairwise; // 1 = the contract was checked element by element (ADR-0013)
  int64_t repaired; // pairwise: elements computed by dot products instead
  int64_t scaled_k; // > 0: K panels, each a product of its own with its own scales, bits and moduli
                    // (ADR-0017), the shortest one of this length; the other fields are those of
                    // the panel with the most moduli. Only reported: such a plan is never certified or fixed.
  int32_t gaussian; // 1 = 2M complex product (ADR-0015): basis_s moduli of kGaussianTables.
                    // Only reported, never serialized or passed in.
  int32_t cs_scaling; // 1 = per-vector Cauchy-Schwarz scaling (NativeLevel)
  uint64_t workspace_bytes;
  RejectReason fallback_reason; // why, when scheme == Native
};

// Is there device code for this architecture? Everything else runs natively, without
// launching any kernel of this library.
bool arch_supported(const DeviceCaps &);

// Smallest s whose L3 budget proves the contract, V0, and the whole problem as
// one block, or M/N blocks if that exceeds workspace_limit. V1 is never chosen
// (slower than V0 at every measured size, GC22). Returns 0 and fills *out (possibly scheme == Native), or
// nonzero on invalid arguments (shape, NaN/negative tolerance, null out).
int plan_select(const ProblemDesc &, const Contract &, const ProblemStats &,
                const DeviceCaps &, KernelPlan *out);

// The smallest 2M basis (ADR-0015) that proves the contract for the real 2M x N x 2K product d of
// a complex one, with the same condition for unique residues as every other plan. False if none does.
struct GaussianPlan {
  int s, qa, qb;
  int chunk[basis::kMaxModuli];
};
bool plan_gaussian(const ProblemDesc &d, const Contract &, const ProblemStats &, GaussianPlan *);

// Proves a ModularCRT plan for THIS input: L4 uniqueness, INT32 chunks, the
// accuracy contract and the workspace size. False for every other scheme. A pairwise
// plan was checked against the contract on the device; here the caller vouches for that.
bool plan_certify(const KernelPlan &, const ProblemDesc &, const Contract &,
                  const ProblemStats &);

// The part that holds for every input: with it, a plan is proved for one input by
// contract_check and sum_length() <= p.sum_length on finite statistics gathered with p.windows
// and p.outliers.
bool plan_certify_static(const KernelPlan &, const ProblemDesc &, const Contract &);

// Workspace slices of a plan.
bool plan_layout(const KernelPlan &, const ProblemDesc &, blas::GemmLayout *);

struct RepairBudget {
  int s, qa, qb; // s = 0: end of the list
};
// Budgets of every basis that could be used with repairs for these statistics, ascending.
// Returns their number.
constexpr int kMaxBudgets = basis::kMaxModuli + 1;
int repair_budgets(const ProblemDesc &, const ProblemStats &, RepairBudget (&out)[kMaxBudgets]);
// Most elements that may be repaired. At the limit they cost as much as 40 moduli, still a
// fraction of the native product, and their list takes 1/16 byte per element of C.
inline int64_t repair_limit(int64_t m, int64_t n) { return m * n / 256 + 64; }
// failing[i] = elements that budgets[i] leaves unproved. Picks the cheapest basis within
// repair_limit: one modulus costs as much as repairing 1 / 10400 of the elements (measured,
// 1808 x 16384 x 2128 on an RTX 5090: 0.3 ms against 0.105 us each). Native if there is none.
int plan_select_repaired(const ProblemDesc &, const Contract &, const ProblemStats &,
                         const DeviceCaps &, const RepairBudget *budgets, int count,
                         const uint64_t *failing, KernelPlan *out);

// Like plan_select when operands are already encoded: s planes at q bits, q = 0
// for an operand that is not. The other side gets the bits that are left. No M/N
// blocks, no Strassen, no outlier split.
struct PreparedBits {
  int s_a, q_a, s_b, q_b;
};
int plan_select_prepared(const ProblemDesc &, const Contract &, const ProblemStats &,
                         const DeviceCaps &, const PreparedBits &, KernelPlan *out);

// binary64 copies the outlier path needs: it reads whole rows of op(B) and
// columns of op(A) contiguously, so the other storage order is transposed.
int64_t outlier_copies(const ProblemDesc &, int outliers);

// Strassen is planned when M, N and K all reach this size: measured loss -3.1% at
// 8192 (experiments/2027-01-01_dgemm_p1) and +13% gain at 16384.
constexpr int64_t kStrassenMin = 16384;

// Strassen takes 7/4 of the planes; if they do not fit, two or three groups of moduli one after
// the other, else p.strassen is dropped. Then
// sets the blocks and workspace_bytes for p.variant and p.basis_s so that
// workspace_bytes <= limit (0 = no limit): M/N blocks with the whole K first; if
// not even one tile of C fits that way, K panels with C in one piece. False if
// nothing fits. panel_k > 0 (a multiple of 128) asks for K panels of that size.
bool plan_blocks(const ProblemDesc &, uint64_t limit, KernelPlan *p,
                 int64_t panel_k = 0);

// Would ProductStats (one more INT8 plane) allow a basis at least two moduli
// smaller than the plan found without them? bound_ij >= (2^-qa + 2^-qb)/2 * S_ij
// whenever row i and column j are inexact, so no relaxed plan has q < 53.
bool product_stats_useful(const ProblemDesc &, const Contract &,
                          const ProblemStats &, const KernelPlan &);

// Contract inequality alone, for a given bit budget.
bool contract_holds(const Contract &, const ProblemStats &, int64_t k, int qa,
                    int qb);

// Fixed little-endian encoding. plan_serialize returns the encoded size and
// writes only if cap is large enough; plan_deserialize returns 0, 1 for a bad
// argument / truncated buffer / bad magic, 2 for another version.
constexpr uint32_t kPlanVersion = 8;
size_t plan_serialize(const KernelPlan &, void *buf, size_t cap);
int plan_deserialize(const void *buf, size_t len, KernelPlan *out);

// ProductStats of pairs of prepared operands, by generation. The statistics describe the data,
// not a contract, and prepared data do not change, so an entry stays valid until one of the two
// operands is released. A new entry takes the place of those.
struct BoundEntry {
  ProductStats stats;
  std::weak_ptr<const int> a, b; // Prepared::alive
};
using BoundCache = std::map<std::pair<uint64_t, uint64_t>, BoundEntry>;

// Remembers the basis size chosen for similar problems. A hit replaces the
// search by two certificates on the current statistics (s proves the contract,
// s - 1 does not), so results never depend on the call history.
// Not thread safe, like the handle that will own it (Task 19).
class PlanCache {
public:
  int select(const ProblemDesc &, const Contract &, const ProblemStats &,
             const DeviceCaps &, KernelPlan *out);
  int64_t hits = 0, misses = 0;

private:
  using Key = std::tuple<int, int, int, int, int, int, int, int, int, int, int, int,
                         uint64_t, uint64_t, uint64_t>;
  std::map<Key, int> s_;
};
} // namespace residuum::dispatch
