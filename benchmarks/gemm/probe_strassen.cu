// Is one level of Strassen-Winograd over the residue rings worth it?
// N x N x N, s planes. Times each part back to back on real encoded residues:
//   classic   modgemm_tn_batched at N
//   7 half    the 7 products at N/2 with the same production kernel
//   pre 7/4   read 4 quadrants, write the 7 Winograd operands / only repack 4
//   post 7/4  read 7 products, write 4 residue quadrants / only repack 4
// (7) - (4) is the extra cost if the sums were fused into encode and CRT; (7)
// alone is the cost of separate passes. The result must equal classic byte for
// byte. Usage: probe_strassen N [seconds] [s]
#include "arithmetic/bounds/plan_bits.h"
#include "kernels/sm120/encode/encode.h"
#include "kernels/sm120/int8_gemm/modgemm.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <vector>
using namespace residuum;
using namespace residuum::arith;
#define OK(x)                                                                  \
  do {                                                                         \
    if (int e_ = int(x)) {                                                     \
      fprintf(stderr, "%s:%d rc=%d %s\n", __FILE__, __LINE__, e_, #x);         \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)

struct Params {
  int p[24];
};
constexpr int kThreads = 256, kRows = 16; // a block covers 16 rows x 4096 bytes

union Vec {
  uint4 v;
  int8_t b[16];
  uint8_t u[16];
};

// x in [-2R, 2R] -> centered residue, same convention as residue_centered.
__device__ __forceinline__ int center(int x, int p) {
  if (x > p / 2)
    x -= p;
  if (x < -((p - 1) / 2))
    x += p;
  return x;
}
__device__ __forceinline__ int add(int a, int b, int p) {
  int x = a + b;
  return x >= p ? x - p : x;
}
__device__ __forceinline__ int sub(int a, int b, int p) {
  int x = a - b;
  return x < 0 ? x + p : x;
}

// X: K-major planes [(l * N + r) * N + k]. P: operand o of product o as s
// contiguous h x h planes. side 0 = A (r is i), 1 = B (r is j).
template <int Out>
__global__ void __launch_bounds__(kThreads)
pre_kernel(Params prm, int side, int64_t h, const int8_t *__restrict__ X,
           int8_t *__restrict__ P) {
  const int s = gridDim.z, l = blockIdx.z, p = prm.p[l];
  const int64_t k = int64_t(blockIdx.x) * kThreads * 16 + threadIdx.x * 16;
  if (k >= h)
    return;
  const int64_t N = 2 * h;
  for (int q = 0; q < kRows; ++q) {
    const int64_t r = int64_t(blockIdx.y) * kRows + q;
    if (r >= h)
      return;
    auto in = [&](int hr, int hk) {
      Vec x;
      x.v = *reinterpret_cast<const uint4 *>(
          X + (l * N + r + hr * h) * N + k + hk * h);
      return x;
    };
    auto out = [&](int o, const Vec &x) {
      *reinterpret_cast<uint4 *>(P + ((int64_t(o) * s + l) * h + r) * h + k) = x.v;
    };
    // x11, x12, x21, x22 in the usual (row, column) sense of A and B.
    const Vec x11 = in(0, 0), x22 = in(1, 1);
    const Vec x12 = side ? in(1, 0) : in(0, 1), x21 = side ? in(0, 1) : in(1, 0);
    if constexpr (Out == 4) {
      out(0, x11), out(1, x12), out(2, x21), out(3, x22);
    } else {
      Vec y1, y2, y3, y4;
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        const int a = x11.b[i], b = x12.b[i], c = x21.b[i], d = x22.b[i];
        int t1, t2, t3, t4;
        if (side) {
          t1 = center(b - a, p), t2 = center(d - t1, p);
          t3 = center(d - b, p), t4 = center(t2 - c, p);
        } else {
          t1 = center(c + d, p), t2 = center(t1 - a, p);
          t3 = center(a - c, p), t4 = center(b - t2, p);
        }
        y1.b[i] = t1, y2.b[i] = t2, y3.b[i] = t3, y4.b[i] = t4;
      }
      out(0, x11), out(1, side ? x21 : x12), out(2, side ? x22 : y4);
      out(3, side ? y4 : x22), out(4, y1), out(5, y2), out(6, y3);
    }
  }
}

// Q: product o as s contiguous h x h column-major planes. R: N x N planes.
template <int In>
__global__ void __launch_bounds__(kThreads)
post_kernel(Params prm, int64_t h, const uint8_t *__restrict__ Q,
            uint8_t *__restrict__ R) {
  const int s = gridDim.z, l = blockIdx.z, p = prm.p[l];
  const int64_t i = int64_t(blockIdx.x) * kThreads * 16 + threadIdx.x * 16;
  if (i >= h)
    return;
  const int64_t N = 2 * h;
  for (int q = 0; q < kRows; ++q) {
    const int64_t j = int64_t(blockIdx.y) * kRows + q;
    if (j >= h)
      return;
    Vec m[In], c[4];
#pragma unroll
    for (int o = 0; o < In; ++o)
      m[o].v = *reinterpret_cast<const uint4 *>(
          Q + ((int64_t(o) * s + l) * h + j) * h + i);
    if constexpr (In == 4) {
#pragma unroll
      for (int o = 0; o < 4; ++o)
        c[o] = m[o];
    } else {
#pragma unroll
      for (int e = 0; e < 16; ++e) {
        const int u2 = add(m[0].u[e], m[5].u[e], p);
        const int u3 = add(u2, m[6].u[e], p), u4 = add(u2, m[4].u[e], p);
        c[0].u[e] = add(m[0].u[e], m[1].u[e], p);
        c[1].u[e] = add(u4, m[2].u[e], p);
        c[2].u[e] = sub(u3, m[3].u[e], p);
        c[3].u[e] = add(u3, m[4].u[e], p);
      }
    }
#pragma unroll
    for (int o = 0; o < 4; ++o)
      *reinterpret_cast<uint4 *>(R + (l * N + j + (o & 1) * h) * N + i +
                                 (o >> 1) * h) = c[o].v;
  }
}

int main(int argc, char **argv) {
  const int64_t N = argc > 1 ? atoll(argv[1]) : 8192, h = N / 2;
  const double seconds = argc > 2 ? atof(argv[2]) : 1.5;
  const int S = argc > 3 ? atoi(argv[3]) : 16;
  if (h % 16)
    return fprintf(stderr, "N must be a multiple of 32\n"), 1;
  const basis::Table &t = *find_basis(S);
  const size_t e = size_t(N) * size_t(N), planes = e * size_t(S), seven = planes / 4 * 7;
  auto dalloc = [](size_t bytes) {
    void *x;
    OK(cudaMalloc(&x, bytes));
    return x;
  };
  int8_t *X[2], *P[2];
  const BitBudget q = plan_bits(t, N);
  {
    auto *ex = static_cast<int32_t *>(dalloc(size_t(N) * 4));
    auto *exact = static_cast<uint8_t *>(dalloc(size_t(N)));
    auto *u = static_cast<uint32_t *>(dalloc(64));
    std::vector<double> host(e);
    std::mt19937_64 rng(181);
    std::uniform_real_distribution<double> dist(-1, 1);
    for (int w : {0, 1}) {
      for (auto &x : host)
        x = dist(rng);
      auto *d = static_cast<double *>(dalloc(e * 8));
      X[w] = static_cast<int8_t *>(dalloc(planes));
      OK(cudaMemcpy(d, host.data(), e * 8, cudaMemcpyHostToDevice));
      OK(sm120::scan_matrix(nullptr, w, N, N, d, N, w ? q.qb : q.qa,
                            {ex, exact, u, u + 8}));
      OK(w ? sm120::encode_matrix(nullptr, 1, t, N, N, d, N, ex, X[w])
           : sm120::encode_matrix_a_rowmajor(nullptr, t, N, N, d, N, ex, X[w]));
      OK(cudaDeviceSynchronize());
      OK(cudaFree(d));
    }
    OK(cudaFree(ex));
    OK(cudaFree(exact));
    OK(cudaFree(u));
  }
  Params prm{};
  int chunks[24];
  for (int l = 0; l < S; ++l) {
    prm.p[l] = int(t.moduli[l]);
    chunks[l] = int(t.safe_k[l]) / 64 * 64;
  }

  // Median of back-to-back runs, first third dropped.
  auto run = [&](const char *name, const std::function<void()> &call) {
    cudaEvent_t a, b;
    OK(cudaEventCreate(&a));
    OK(cudaEventCreate(&b));
    call();
    std::vector<double> ms;
    const auto t0 = std::chrono::steady_clock::now();
    while (ms.size() < 5 ||
           std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
                   .count() < seconds) {
      OK(cudaEventRecord(a));
      call();
      OK(cudaEventRecord(b));
      OK(cudaEventSynchronize(b));
      float x;
      OK(cudaEventElapsedTime(&x, a, b));
      ms.push_back(x);
    }
    OK(cudaEventDestroy(a));
    OK(cudaEventDestroy(b));
    ms.erase(ms.begin(), ms.begin() + long(ms.size() / 3));
    std::sort(ms.begin(), ms.end());
    const double med = ms[ms.size() / 2];
    printf("  %-10s %9.3f ms  [%9.3f %9.3f]  n=%zu\n", name, med,
           ms[ms.size() / 10], ms[ms.size() - 1 - ms.size() / 10], ms.size());
    fflush(stdout);
    return med;
  };
  const dim3 grid(unsigned((h + kThreads * 16 - 1) / (kThreads * 16)),
                  unsigned((h + kRows - 1) / kRows), unsigned(S));
  const size_t half = size_t(h) * size_t(h) * size_t(S);

  printf("N=%lld s=%d\n", (long long)N, S);
  auto *R = static_cast<uint8_t *>(dalloc(planes));
  const double classic = run("classic", [&] {
    OK(sm120::modgemm_tn_batched(nullptr, S, t.moduli, chunks, N, N, N, X[0],
                                 X[1], R, N));
  });
  std::vector<uint8_t> want(planes), got(planes);
  OK(cudaMemcpy(want.data(), R, planes, cudaMemcpyDeviceToHost));
  OK(cudaFree(R));

  double pre7 = 0, pre4 = 0;
  for (int w : {0, 1}) {
    P[w] = static_cast<int8_t *>(dalloc(seven));
    pre4 += run(w ? "pre4 B" : "pre4 A", [&] {
      pre_kernel<4><<<grid, kThreads>>>(prm, w, h, X[w], P[w]);
      OK(cudaGetLastError());
    });
    pre7 += run(w ? "pre7 B" : "pre7 A", [&] {
      pre_kernel<7><<<grid, kThreads>>>(prm, w, h, X[w], P[w]);
      OK(cudaGetLastError());
    });
    OK(cudaFree(X[w]));
  }
  auto *Q = static_cast<uint8_t *>(dalloc(seven));
  const double products = run("7 half", [&] {
    for (int o = 0; o < 7; ++o)
      OK(sm120::modgemm_tn_batched(nullptr, S, t.moduli, chunks, h, h, h,
                                   P[0] + size_t(o) * half,
                                   P[1] + size_t(o) * half,
                                   Q + size_t(o) * half, h));
  });
  R = static_cast<uint8_t *>(dalloc(planes));
  const double post4 = run("post4", [&] {
    post_kernel<4><<<grid, kThreads>>>(prm, h, Q, R);
    OK(cudaGetLastError());
  });
  const double post7 = run("post7", [&] {
    post_kernel<7><<<grid, kThreads>>>(prm, h, Q, R);
    OK(cudaGetLastError());
  });
  OK(cudaMemcpy(got.data(), R, planes, cudaMemcpyDeviceToHost));
  const bool same = !std::memcmp(want.data(), got.data(), planes);
  const double ops = 2e-9 * S * double(N) * double(N) * double(N);
  const double fused = products + (pre7 - pre4) + (post7 - post4);
  const double separate = products + pre7 + post7;
  printf("  classic %.1f TOPS, half %.1f TOPS\n", ops / classic,
         ops * 7 / 8 / products);
  printf("  products save %.3f ms; separate passes: net %+.3f ms (%+.1f%%); "
         "fused estimate: net %+.3f ms (%+.1f%%); result %s\n",
         classic - products, classic - separate, 100 * (classic / separate - 1),
         classic - fused, 100 * (classic / fused - 1), same ? "same" : "WRONG");
  return same ? 0 : 1;
}
