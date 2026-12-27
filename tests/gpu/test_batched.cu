// B-book Task 22: batched DGEMM. Every member against the CPU reference with its own
// scales; NaN in one member == native batch; gaps between members untouched; pointer
// arrays; parts of a batch under a workspace limit.
#include "dgemm_test_util.h"
#include "runtime/runtime.h"
#include <numeric>
#include <thread>
using namespace residuum;
using namespace residuum::dispatch;
using namespace residuum::runtime;

struct Batch {
  int m, n, k, count;
  char ta, tb;
  std::vector<HostMat> A, B, C;
};
// Member i has the dynamic range of phi = i mod 5 (0 = uniform), so that scales shared
// between members would show.
static Batch make(int m, int n, int k, int count, char ta, char tb, int seed, int phis = 5) {
  Batch b{m, n, k, count, ta, tb, {}, {}, {}};
  std::mt19937_64 rng(uint64_t(seed) * 7919);
  std::uniform_real_distribution<double> u(-1, 1);
  std::normal_distribution<double> g;
  for (int i = 0; i < count; ++i) {
    auto fill_phi = [&](int64_t r, int64_t c, int64_t extra) {
      HostMat x(r, c, r + extra, kQnan);
      for (int64_t q = 0; q < c; ++q)
        for (int64_t p = 0; p < r; ++p)
          x.set(p, q, u(rng) * std::exp(double(i % phis) * g(rng)) * std::exp2(i % 7 * 9 - 20));
      return x;
    };
    b.A.push_back(op_is_t(ta) ? fill_phi(k, m, 1) : fill_phi(m, k, 1));
    b.B.push_back(op_is_t(tb) ? fill_phi(n, k, 2) : fill_phi(k, n, 2));
    b.C.push_back(HostMat(m, n, m + 3, kCanary));
    for (int q = 0; q < n; ++q)
      for (int p = 0; p < m; ++p)
        b.C.back().set(p, q, u(rng));
  }
  return b;
}
// All members in one buffer, `gap` canary elements after each.
struct Packed {
  std::vector<uint64_t> bits;
  int64_t stride;
  Packed(const std::vector<HostMat> &x, int64_t gap) : stride(int64_t(x[0].bits.size()) + gap) {
    for (auto &m : x) {
      bits.insert(bits.end(), m.bits.begin(), m.bits.end());
      bits.insert(bits.end(), size_t(gap), kCanary);
    }
  }
};
static std::vector<uint64_t> want(const Batch &b, const KernelPlan &kp, double alpha, double beta,
                                  int64_t gap) {
  std::vector<std::vector<uint64_t>> part(static_cast<size_t>(b.count));
  std::vector<std::thread> pool;
  for (int w = 0; w < 16; ++w)
    pool.emplace_back([&, w] {
      for (int i = w; i < b.count; i += 16)
        part[size_t(i)] = expected_c(DgemmPlan{M1Variant::V0, kp.basis_s, kp.qa, kp.qb}, b.ta,
                                     b.tb, b.m, b.n, b.k, alpha, b.A[size_t(i)], b.B[size_t(i)],
                                     beta, b.C[size_t(i)]);
    });
  for (auto &t : pool)
    t.join();
  std::vector<uint64_t> out;
  for (auto &p : part) {
    out.insert(out.end(), p.begin(), p.end());
    out.insert(out.end(), size_t(gap), kCanary);
  }
  return out;
}
static const char kOps[][2] = {{'N', 'N'}, {'T', 'N'}, {'N', 'T'}, {'T', 'T'}};
static const double kAb[][2] = {{1, 0}, {-2.5, 0}, {0.3, 0.5}};

struct Run {
  int rc;
  std::vector<uint64_t> C;
  KernelPlan plan;
};
static Run strided(Handle *h, const Batch &b, const Contract &c, double alpha, double beta,
                   int64_t gap = 5, bool native = true) {
  // Without a gap the members form one matrix, which is then read in place.
  const Packed A(b.A, b.count % 2 ? 0 : 3), B(b.B, 0), C(b.C, gap);
  DevBuf a(A.bits, 1), bb(B.bits, 1), cc(C.bits, 1);
  Run r;
  r.rc = dgemm_batched(h, nullptr, c,
                       {b.ta, b.tb, b.m, b.n, b.k, alpha, {a.ptr, A.stride}, b.A[0].ld,
                        {bb.ptr, B.stride}, b.B[0].ld, beta, {cc.ptr, C.stride}, b.C[0].ld,
                        b.count},
                       native);
  CUDA_OK(cudaDeviceSynchronize());
  REQUIRE(!plan_info(h, &r.plan));
  r.C = cc.read();
  return r;
}

static void test_grid(Handle *h, bool small) {
  const int sizes[] = {4, 16, 33, 128};
  int emulated = 0, native = 0, it = 0;
  for (int count : {1, 2, 17, 1000})
    for (int m : sizes)
      for (int n : sizes)
        for (int k : sizes) {
          ++it;
          // 1000 members: the CPU reference limits this to small shapes and a few large.
          if ((count == 1000 && int64_t(m) * n * k > 33 * 33 * 33 && it % 13) || (small && it % 9))
            continue;
          auto &op = kOps[it % 4];
          auto &ab = kAb[it % 3];
          for (Accuracy acc : {Accuracy::NativeCompat, Accuracy::FastFp64}) {
            const Batch b = make(m, n, k, count, op[0], op[1], it, acc == Accuracy::FastFp64 ? 5 : 3);
            const Run r = strided(h, b, {acc}, ab[0], ab[1]);
            REQUIRE(r.rc == 0);
            if (r.plan.scheme != Scheme::ModularCRT) {
              ++native;
              continue;
            }
            compare_c(r.C, want(b, r.plan, ab[0], ab[1], 5), "batch", m, n, k);
            ++emulated;
          }
        }
  REQUIRE(emulated > native);
  printf("PASS batches of 1, 2, 17, 1000, shapes {4,16,33,128}^3, own dynamic range per member: "
         "%d == reference member by member, %d ran natively\n", emulated, native);
}

static void test_native(Handle *h) {
  NativeBlas *ref;
  REQUIRE(!native_create(&ref, 0));
  int count = 0;
  for (auto &op : kOps)
    for (auto &ab : kAb) {
      Batch b = make(33, 20, 40, 9, op[0], op[1], 900 + count, 1);
      b.A[size_t(count % 9)].set(2, 3, count % 2 ? NAN : INFINITY);
      const Run r = strided(h, b, {}, ab[0], ab[1]);
      REQUIRE(!r.rc && r.plan.scheme == Scheme::Native &&
              r.plan.fallback_reason == RejectReason::NonFinite);
      const Packed A(b.A, 3), B(b.B, 0), C(b.C, 5);
      DevBuf a(A.bits, 1), bb(B.bits, 1), cc(C.bits, 1);
      REQUIRE(!native_dgemm_strided(ref, nullptr, op_is_t(op[0]), op_is_t(op[1]), 33, 20, 40,
                                    ab[0], a.ptr, b.A[0].ld, A.stride, bb.ptr, b.B[0].ld,
                                    B.stride, ab[1], cc.ptr, b.C[0].ld, C.stride, 9));
      CUDA_OK(cudaDeviceSynchronize());
      compare_c(r.C, cc.read(), "native batch", 33, 20, 40);
      const Run off = strided(h, b, {}, ab[0], ab[1], 5, false);
      REQUIRE(off.rc == int(M1Status::NonFinite));
      compare_c(off.C, C.bits, "native off", 33, 20, 40);
      ++count;
    }
  printf("PASS one member with Inf / NaN: the batch equals the native batch (%d cases); C "
         "untouched without fallback\n", count);

  // The SmallProblem rule with a file that always prefers native.
  cudaDeviceProp gpu;
  CUDA_OK(cudaGetDeviceProperties(&gpu, 0));
  const char *device = gpu.name;
  FILE *f = fopen("test_batched_tuning.txt", "w");
  REQUIRE(f);
  fprintf(f, "residuum-tuning 1\ndevice %s\nversion 0.0.0\nours_ms 1e9 0 0\nnative_ms 0 0\n",
          device);
  fclose(f);
  REQUIRE(!load_tuning(h, "test_batched_tuning.txt"));
  remove("test_batched_tuning.txt");
  for (int members : {1, 9}) {
    const Batch b = make(33, 20, 40, members, 'T', 'N', 77, 1);
    const Packed A(b.A, 3), B(b.B, 0), C(b.C, 5);
    DevBuf a(A.bits, 1), bb(B.bits, 1), cc(C.bits, 1), one(C.bits, 1);
    const Run r = strided(h, b, {}, .3, .5);
    REQUIRE(!r.rc && r.plan.fallback_reason == RejectReason::SmallProblem);
    REQUIRE(!native_dgemm_strided(ref, nullptr, true, false, 33, 20, 40, .3, a.ptr, b.A[0].ld,
                                  A.stride, bb.ptr, b.B[0].ld, B.stride, .5, cc.ptr, b.C[0].ld,
                                  C.stride, members));
    CUDA_OK(cudaDeviceSynchronize());
    compare_c(r.C, cc.read(), "small batch", 33, 20, 40);
    REQUIRE(strided(h, b, {}, .3, .5, 5, false).plan.scheme == Scheme::ModularCRT);
    // The single call: the first member only.
    REQUIRE(!native_dgemm(ref, nullptr, true, false, 33, 20, 40, .3, a.ptr, b.A[0].ld, bb.ptr,
                          b.B[0].ld, .5, one.ptr, b.C[0].ld));
    CUDA_OK(cudaDeviceSynchronize());
    const auto want = one.read();
    DevBuf got(C.bits, 1);
    REQUIRE(!dgemm(h, nullptr, {}, 'T', 'N', 33, 20, 40, .3, a.ptr, b.A[0].ld, bb.ptr, b.B[0].ld,
                   .5, got.ptr, b.C[0].ld));
    CUDA_OK(cudaDeviceSynchronize());
    REQUIRE(last_call(h).kernel_plan.fallback_reason == RejectReason::SmallProblem);
    compare_c(got.read(), want, "small call", 33, 20, 40);
  }
  REQUIRE(!load_tuning(h, nullptr));
  REQUIRE(!native_destroy(ref));
  printf("PASS small problems: batch and single call equal cuBLAS native bit for bit\n");
}

// A limit that holds only a few members: same bits, also with |A||B| windows.
static void test_parts(Handle *h) {
  int parts = 0;
  for (int phis : {1, 3})
    for (auto &op : kOps) {
      const Batch b = make(70, 50, 90, 23, op[0], op[1], 1000 + parts, phis);
      const Run whole = strided(h, b, {}, 0.3, 0.5);
      REQUIRE(!whole.rc && whole.plan.scheme == Scheme::ModularCRT);
      compare_c(whole.C, want(b, whole.plan, 0.3, 0.5, 5), "whole", 70, 50, 90);
      Contract c;
      c.workspace_limit = whole.plan.workspace_bytes / 5;
      const Run part = strided(h, b, c, 0.3, 0.5);
      REQUIRE(!part.rc && part.plan.scheme == Scheme::ModularCRT &&
              part.plan.workspace_bytes <= c.workspace_limit);
      compare_c(part.C, want(b, part.plan, 0.3, 0.5, 5), "parts", 70, 50, 90);
      c.workspace_limit = 1000;
      REQUIRE(strided(h, b, c, 0.3, 0.5, 5, false).rc == int(M1Status::PlanRejected));
      ++parts;
    }
  // More members than one launch takes.
  const Batch many = make(3, 2, 5, 3000, 'N', 'T', 5, 1);
  const Run r = strided(h, many, {}, 1, 0);
  REQUIRE(!r.rc && r.plan.scheme == Scheme::ModularCRT);
  compare_c(r.C, want(many, r.plan, 1, 0, 5), "many", 3, 2, 5);
  // Members larger than one block, through the TMA kernel.
  const Batch big = make(300, 200, 272, 5, 'N', 'N', 6, 3);
  const Run g = strided(h, big, {}, -2.5, 0);
  REQUIRE(!g.rc && g.plan.scheme == Scheme::ModularCRT);
  compare_c(g.C, want(big, g.plan, -2.5, 0, 5), "big", 300, 200, 272);
  printf("PASS parts of a batch under a limit (%d), 3000 members, members of 300 x 200 x 272\n",
         parts);
}

static void test_pointers(Handle *h) {
  for (auto &op : kOps) {
    const int count = 19;
    Batch b = make(40, 33, 64, count, op[0], op[1], 77, 3);
    b.A[4] = b.A[11]; // two members share A
    const Packed A(b.A, 1), B(b.B, 2), C(b.C, 5);
    DevBuf a(A.bits, 0), bb(B.bits, 0), cc(C.bits, 0);
    std::vector<int> order(count);
    std::iota(order.begin(), order.end(), 0);
    std::shuffle(order.begin(), order.end(), std::mt19937(5));
    std::vector<double *> list(3 * count);
    for (int i = 0; i < count; ++i) {
      const int at = order[size_t(i)];
      list[size_t(i)] = a.ptr + (at == 4 ? 11 : at) * A.stride;
      list[size_t(count + i)] = bb.ptr + at * B.stride;
      list[size_t(2 * count + i)] = cc.ptr + at * C.stride;
    }
    double **d;
    CUDA_OK(cudaMalloc(&d, list.size() * 8));
    CUDA_OK(cudaMemcpy(d, list.data(), list.size() * 8, cudaMemcpyHostToDevice));
    REQUIRE(!dgemm_batched(h, nullptr, {},
                           {op[0], op[1], 40, 33, 64, 0.3, {nullptr, 0, d}, b.A[0].ld,
                            {nullptr, 0, d + count}, b.B[0].ld, 0.5, {nullptr, 0, d + 2 * count},
                            b.C[0].ld, count}));
    CUDA_OK(cudaDeviceSynchronize());
    KernelPlan kp;
    REQUIRE(!plan_info(h, &kp) && kp.scheme == Scheme::ModularCRT);
    compare_c(cc.read(), want(b, kp, 0.3, 0.5, 5), "pointers", 40, 33, 64);
    CUDA_OK(cudaFree(d));
  }
  printf("PASS pointer arrays in any order, two members sharing A\n");
}

static void test_trivial(Handle *h) {
  const Batch b = make(20, 10, 30, 7, 'N', 'N', 8, 1);
  const Packed C(b.C, 5);
  for (double beta : {0., 1., -2.5})
    for (int64_t k : {0, 30}) {
      DevBuf cc(C.bits, 0);
      REQUIRE(!dgemm_batched(h, nullptr, {},
                             {'N', 'N', 20, 10, k, k ? 0. : 1., {}, 20, {}, 30, beta,
                              {cc.ptr, C.stride}, b.C[0].ld, 7}));
      CUDA_OK(cudaDeviceSynchronize());
      compare_c(cc.read(), want(b, {.basis_s = 16}, 0, beta, 5), "trivial", 20, 10, k);
    }
  DevBuf cc(C.bits, 0);
  auto rc = [&](int64_t m, int64_t lda, int64_t stride_c, int64_t batch) {
    return dgemm_batched(h, nullptr, {},
                         {'N', 'N', m, 10, 30, 1, {cc.ptr, 0}, lda, {cc.ptr, 0}, 30, 0,
                          {cc.ptr, stride_c}, 23, batch});
  };
  REQUIRE(rc(0, 20, 0, 7) == 0 && rc(20, 20, 0, 0) == 0);
  for (int bad : {rc(-1, 20, 230, 7), rc(20, 19, 230, 7), rc(20, 20, 226, 7), rc(20, 20, 230, -1)})
    REQUIRE(bad == int(M1Status::InvalidValue));
  CUDA_OK(cudaDeviceSynchronize());
  compare_c(cc.read(), C.bits, "invalid", 20, 10, 30);
  printf("PASS alpha = 0 / k = 0 without A and B, empty batches, bad arguments\n");
}

int main(int argc, char **argv) {
  const bool mem = argc > 1 && !std::strcmp(argv[1], "--memcheck");
  Handle *h;
  REQUIRE(!create(&h));
  test_trivial(h);
  test_native(h);
  test_pointers(h);
  test_parts(h);
  test_grid(h, mem);
  REQUIRE(!destroy(h));
  printf("ALL TASK 22 TESTS PASSED\n");
}
