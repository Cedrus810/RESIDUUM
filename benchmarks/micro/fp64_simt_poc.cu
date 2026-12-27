// Microbenchmark PoC for Class-2 (non-GEMM) FP64 emulation on consumer GPUs (SM120 / RTX 5090):
// Compares native binary64 vs SIMT FP32-based double-float (df64, ~48b), fast double-float
// (df64_fast, ~47b), and triple-float (tf64, ~71b, strictly > 53b) on:
//   1. Pure FMA-bound inner loop (0 DRAM traffic, matching ERI's <0.2% DRAM / 86% FP64-busy profile)
//   2. Rys-quadrature-like recurrence + Horner evaluation + contraction (realistic ERI compute mix)
//
// Build (SM120):
//   nvcc -O3 -std=c++20 -arch=sm_120 --ptxas-options=-v benchmarks/micro/fp64_simt_poc.cu -o /tmp/fp64_simt_poc
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <vector>

#define CHECK_CUDA(x)                                                               \
  do {                                                                              \
    cudaError_t err = (x);                                                          \
    if (err != cudaSuccess) {                                                       \
      fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,                 \
              cudaGetErrorString(err));                                             \
      exit(1);                                                                      \
    }                                                                               \
  } while (0)

// ---------------- Error-free transformations in FP32 ----------------
__device__ __forceinline__ void two_sum(float a, float b, float &s, float &e) {
  s = __fadd_rn(a, b);
  float v = __fsub_rn(s, a);
  e = __fadd_rn(__fsub_rn(a, __fsub_rn(s, v)), __fsub_rn(b, v));
}

__device__ __forceinline__ void quick_two_sum(float a, float b, float &s, float &e) {
  s = __fadd_rn(a, b);
  e = __fsub_rn(b, __fsub_rn(s, a));
}

__device__ __forceinline__ void two_prod(float a, float b, float &p, float &e) {
  p = __fmul_rn(a, b);
  e = __fmaf_rn(a, b, -p);
}

// ---------------- Double-float (float2, ~48 bits) ----------------
struct df64 {
  float hi, lo;
};

__device__ __forceinline__ df64 df_from_double(double x) {
  float hi = __double2float_rn(x);
  float lo = __double2float_rn(x - double(hi));
  return {hi, lo};
}

__device__ __forceinline__ double df_to_double(df64 x) {
  return double(x.hi) + double(x.lo);
}

__device__ __forceinline__ df64 df_add(df64 a, df64 b) {
  float s, e;
  two_sum(a.hi, b.hi, s, e);
  e = __fadd_rn(e, __fadd_rn(a.lo, b.lo));
  float hi, lo;
  quick_two_sum(s, e, hi, lo);
  return {hi, lo};
}

__device__ __forceinline__ df64 df_mul(df64 a, df64 b) {
  float p, e;
  two_prod(a.hi, b.hi, p, e);
  e = __fmaf_rn(a.hi, b.lo, e);
  e = __fmaf_rn(a.lo, b.hi, e);
  float hi, lo;
  quick_two_sum(p, e, hi, lo);
  return {hi, lo};
}

__device__ __forceinline__ df64 df_fma(df64 a, df64 b, df64 c) {
  return df_add(df_mul(a, b), c);
}

// Fast double-float FMA: skips one renormalization between mul and add
__device__ __forceinline__ df64 df_fma_fast(df64 a, df64 b, df64 c) {
  float p, pe;
  two_prod(a.hi, b.hi, p, pe);
  pe = __fmaf_rn(a.hi, b.lo, pe);
  pe = __fmaf_rn(a.lo, b.hi, pe);
  float s, se;
  two_sum(p, c.hi, s, se);
  se = __fadd_rn(se, __fadd_rn(pe, c.lo));
  float hi, lo;
  quick_two_sum(s, se, hi, lo);
  return {hi, lo};
}

// ---------------- Triple-float (float3, ~71 bits, strictly > FP64 53 bits) ----------------
struct tf64 {
  float x0, x1, x2;
};

__device__ __forceinline__ tf64 tf_from_double(double x) {
  float x0 = __double2float_rn(x);
  double r1 = x - double(x0);
  float x1 = __double2float_rn(r1);
  float x2 = __double2float_rn(r1 - double(x1));
  return {x0, x1, x2};
}

__device__ __forceinline__ double tf_to_double(tf64 a) {
  return double(a.x0) + (double(a.x1) + double(a.x2));
}

__device__ __forceinline__ tf64 tf_renorm(float c0, float c1, float c2, float c3) {
  float s0, s1, s2, e;
  quick_two_sum(c2, c3, s2, e);
  quick_two_sum(c1, s2, s1, c2);
  quick_two_sum(c0, s1, s0, c1);
  quick_two_sum(c1, c2, s1, c2);
  quick_two_sum(s0, s1, c0, c1);
  return {c0, c1, __fadd_rn(c2, e)};
}

__device__ __forceinline__ tf64 tf_add(tf64 a, tf64 b) {
  float s0, e0, s1, e1, s2, e2;
  two_sum(a.x0, b.x0, s0, e0);
  two_sum(a.x1, b.x1, s1, e1);
  two_sum(a.x2, b.x2, s2, e2);
  float t1, te1;
  two_sum(s1, e0, t1, te1);
  float t2 = __fadd_rn(__fadd_rn(s2, e1), te1);
  return tf_renorm(s0, t1, t2, e2);
}

__device__ __forceinline__ tf64 tf_mul(tf64 a, tf64 b) {
  float p0, e0;
  two_prod(a.x0, b.x0, p0, e0);
  float p1a, e1a, p1b, e1b;
  two_prod(a.x0, b.x1, p1a, e1a);
  two_prod(a.x1, b.x0, p1b, e1b);
  float s1, se1;
  two_sum(p1a, p1b, s1, se1);
  float t1, te1;
  two_sum(e0, s1, t1, te1);
  float t2 = __fmaf_rn(a.x0, b.x2, __fmaf_rn(a.x2, b.x0, __fmaf_rn(a.x1, b.x1,
             __fadd_rn(__fadd_rn(e1a, e1b), __fadd_rn(se1, te1)))));
  return tf_renorm(p0, t1, t2, 0.0f);
}

__device__ __forceinline__ tf64 tf_fma(tf64 a, tf64 b, tf64 c) {
  return tf_add(tf_mul(a, b), c);
}

// ---------------- Kernel 1: Pure FMA-bound (4 independent chains, 0 DRAM) ----------------
constexpr int kIters = 2048;

__global__ void k_fma_double(const double *__restrict__ in, double *__restrict__ out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  double a = in[i], b = in[i + n];
  double y0 = 1.0, y1 = 0.5, y2 = -0.25, y3 = 0.125;
  #pragma unroll 4
  for (int it = 0; it < kIters; ++it) {
    y0 = fma(a, y0, b);
    y1 = fma(a, y1, b);
    y2 = fma(a, y2, b);
    y3 = fma(a, y3, b);
  }
  out[i] = (y0 + y1) + (y2 + y3);
}

__global__ void k_fma_df64(const double *__restrict__ in, double *__restrict__ out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  df64 a = df_from_double(in[i]), b = df_from_double(in[i + n]);
  df64 y0 = {1.0f, 0.0f}, y1 = {0.5f, 0.0f}, y2 = {-0.25f, 0.0f}, y3 = {0.125f, 0.0f};
  #pragma unroll 4
  for (int it = 0; it < kIters; ++it) {
    y0 = df_fma(a, y0, b);
    y1 = df_fma(a, y1, b);
    y2 = df_fma(a, y2, b);
    y3 = df_fma(a, y3, b);
  }
  out[i] = df_to_double(df_add(df_add(y0, y1), df_add(y2, y3)));
}

__global__ void k_fma_df64_fast(const double *__restrict__ in, double *__restrict__ out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  df64 a = df_from_double(in[i]), b = df_from_double(in[i + n]);
  df64 y0 = {1.0f, 0.0f}, y1 = {0.5f, 0.0f}, y2 = {-0.25f, 0.0f}, y3 = {0.125f, 0.0f};
  #pragma unroll 4
  for (int it = 0; it < kIters; ++it) {
    y0 = df_fma_fast(a, y0, b);
    y1 = df_fma_fast(a, y1, b);
    y2 = df_fma_fast(a, y2, b);
    y3 = df_fma_fast(a, y3, b);
  }
  out[i] = df_to_double(df_add(df_add(y0, y1), df_add(y2, y3)));
}

__global__ void k_fma_tf64(const double *__restrict__ in, double *__restrict__ out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  tf64 a = tf_from_double(in[i]), b = tf_from_double(in[i + n]);
  tf64 y0 = {1.0f, 0.0f, 0.0f}, y1 = {0.5f, 0.0f, 0.0f}, y2 = {-0.25f, 0.0f, 0.0f}, y3 = {0.125f, 0.0f, 0.0f};
  #pragma unroll 4
  for (int it = 0; it < kIters; ++it) {
    y0 = tf_fma(a, y0, b);
    y1 = tf_fma(a, y1, b);
    y2 = tf_fma(a, y2, b);
    y3 = tf_fma(a, y3, b);
  }
  out[i] = tf_to_double(tf_add(tf_add(y0, y1), tf_add(y2, y3)));
}

__global__ void k_fma_fp32(const double *__restrict__ in, double *__restrict__ out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float a = __double2float_rn(in[i]), b = __double2float_rn(in[i + n]);
  float y0 = 1.0f, y1 = 0.5f, y2 = -0.25f, y3 = 0.125f;
  #pragma unroll 4
  for (int it = 0; it < kIters; ++it) {
    y0 = fmaf(a, y0, b);
    y1 = fmaf(a, y1, b);
    y2 = fmaf(a, y2, b);
    y3 = fmaf(a, y3, b);
  }
  out[i] = double((y0 + y1) + (y2 + y3));
}

// ---------------- Kernel 2: Rys-like 3-term recurrence + 4x4 contraction ----------------
// Mimics vertical recurrence g[m] = c1 * g[m-1] + c2 * m * g[m-2] and outer contraction
constexpr int kRysOuter = 128;

__global__ void k_rys_double(const double *__restrict__ in, double *__restrict__ out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  double c1 = in[i], c2 = in[i + n], c3 = in[i + 2 * n];
  double acc = 0.0;
  for (int q = 0; q < kRysOuter; ++q) {
    double r = fma(c3, double(q) * 0.0078125, c1);
    double g0 = 1.0, g1 = r;
    double g2 = fma(r, g1, c2 * g0);
    double g3 = fma(r, g2, (2.0 * c2) * g1);
    double g4 = fma(r, g3, (3.0 * c2) * g2);
    double g5 = fma(r, g4, (4.0 * c2) * g3);
    // 4x4 contraction with recurrence values
    double s0 = fma(g0, g2, fma(g1, g3, fma(g2, g4, g3 * g5)));
    double s1 = fma(g0, g3, fma(g1, g4, fma(g2, g5, g4 * g5)));
    acc = fma(s0, s1, acc);
  }
  out[i] = acc;
}

__global__ void k_rys_df64(const double *__restrict__ in, double *__restrict__ out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  df64 c1 = df_from_double(in[i]), c2 = df_from_double(in[i + n]), c3 = df_from_double(in[i + 2 * n]);
  df64 acc = {0.0f, 0.0f};
  for (int q = 0; q < kRysOuter; ++q) {
    df64 r = df_fma_fast(c3, {float(q) * 0.0078125f, 0.0f}, c1);
    df64 g0 = {1.0f, 0.0f}, g1 = r;
    df64 g2 = df_fma_fast(r, g1, df_mul(c2, g0));
    df64 g3 = df_fma_fast(r, g2, df_mul(df_mul({2.0f, 0.0f}, c2), g1));
    df64 g4 = df_fma_fast(r, g3, df_mul(df_mul({3.0f, 0.0f}, c2), g2));
    df64 g5 = df_fma_fast(r, g4, df_mul(df_mul({4.0f, 0.0f}, c2), g3));
    df64 s0 = df_fma_fast(g0, g2, df_fma_fast(g1, g3, df_fma_fast(g2, g4, df_mul(g3, g5))));
    df64 s1 = df_fma_fast(g0, g3, df_fma_fast(g1, g4, df_fma_fast(g2, g5, df_mul(g4, g5))));
    acc = df_fma_fast(s0, s1, acc);
  }
  out[i] = df_to_double(acc);
}

__global__ void k_rys_tf64(const double *__restrict__ in, double *__restrict__ out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  tf64 c1 = tf_from_double(in[i]), c2 = tf_from_double(in[i + n]), c3 = tf_from_double(in[i + 2 * n]);
  tf64 acc = {0.0f, 0.0f, 0.0f};
  for (int q = 0; q < kRysOuter; ++q) {
    tf64 r = tf_fma(c3, {float(q) * 0.0078125f, 0.0f, 0.0f}, c1);
    tf64 g0 = {1.0f, 0.0f, 0.0f}, g1 = r;
    tf64 g2 = tf_fma(r, g1, tf_mul(c2, g0));
    tf64 g3 = tf_fma(r, g2, tf_mul(tf_mul({2.0f, 0.0f, 0.0f}, c2), g1));
    tf64 g4 = tf_fma(r, g3, tf_mul(tf_mul({3.0f, 0.0f, 0.0f}, c2), g2));
    tf64 g5 = tf_fma(r, g4, tf_mul(tf_mul({4.0f, 0.0f, 0.0f}, c2), g3));
    tf64 s0 = tf_fma(g0, g2, tf_fma(g1, g3, tf_fma(g2, g4, tf_mul(g3, g5))));
    tf64 s1 = tf_fma(g0, g3, tf_fma(g1, g4, tf_fma(g2, g5, tf_mul(g4, g5))));
    acc = tf_fma(s0, s1, acc);
  }
  out[i] = tf_to_double(acc);
}

template <typename F>
double time_kernel(F launch, int warmup = 5, int reps = 30) {
  for (int i = 0; i < warmup; ++i) launch();
  CHECK_CUDA(cudaDeviceSynchronize());
  cudaEvent_t t0, t1;
  CHECK_CUDA(cudaEventCreate(&t0));
  CHECK_CUDA(cudaEventCreate(&t1));
  CHECK_CUDA(cudaEventRecord(t0));
  for (int i = 0; i < reps; ++i) launch();
  CHECK_CUDA(cudaEventRecord(t1));
  CHECK_CUDA(cudaEventSynchronize(t1));
  float ms = 0.0f;
  CHECK_CUDA(cudaEventElapsedTime(&ms, t0, t1));
  CHECK_CUDA(cudaEventDestroy(t0));
  CHECK_CUDA(cudaEventDestroy(t1));
  return double(ms) / reps;
}

double max_rel_err(const std::vector<double> &ref, const std::vector<double> &got) {
  double worst = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    double denom = std::fabs(ref[i]);
    double err = denom > 0 ? std::fabs(got[i] - ref[i]) / denom : std::fabs(got[i]);
    if (err > worst) worst = err;
  }
  return worst;
}

int main() {
  cudaDeviceProp prop;
  CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
  printf("Device: %s (SM %d.%d, %d SMs)\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);

  const int n = 1 << 18; // 262,144 threads (fills 170 SMs comfortably)
  const int block = 256, grid = (n + block - 1) / block;
  std::vector<double> h_in(3 * n), h_ref(n), h_out(n);
  for (int i = 0; i < n; ++i) {
    // Contractive |a| < 0.99 so 2048 iterations stay well-scaled without overflow
    h_in[i] = 0.5 + 0.45 * std::sin(double(i) * 0.123456789);
    h_in[i + n] = 0.1 + 0.08 * std::cos(double(i) * 0.987654321);
    h_in[i + 2 * n] = 0.05 + 0.03 * std::sin(double(i) * 0.314159265);
  }
  double *d_in = nullptr, *d_out = nullptr;
  CHECK_CUDA(cudaMalloc(&d_in, 3 * size_t(n) * sizeof(double)));
  CHECK_CUDA(cudaMalloc(&d_out, size_t(n) * sizeof(double)));
  CHECK_CUDA(cudaMemcpy(d_in, h_in.data(), 3 * size_t(n) * sizeof(double), cudaMemcpyHostToDevice));

  auto run_one = [&](const char *name, auto kernel, double base_ms, bool is_ref) {
    double ms = time_kernel([&] { kernel<<<grid, block>>>(d_in, d_out, n); });
    CHECK_CUDA(cudaMemcpy(h_out.data(), d_out, size_t(n) * sizeof(double), cudaMemcpyDeviceToHost));
    if (is_ref) h_ref = h_out;
    double rel = is_ref ? 0.0 : max_rel_err(h_ref, h_out);
    printf("%-18s  %8.3f ms  %6.2fx  max_rel_err = %.3e\n",
           name, ms, base_ms > 0 ? base_ms / ms : 1.0, rel);
    return ms;
  };

  printf("\n=== 1. Pure FMA loop (%d threads x %d iters x 4 chains) ===\n", n, kIters);
  double base_fma = run_one("native double", k_fma_double, 0.0, true);
  run_one("df64 (~48b)", k_fma_df64, base_fma, false);
  run_one("df64_fast (~47b)", k_fma_df64_fast, base_fma, false);
  run_one("tf64 (~71b)", k_fma_tf64, base_fma, false);
  run_one("fp32 (ceiling)", k_fma_fp32, base_fma, false);

  printf("\n=== 2. Rys-like recurrence + 4x4 contraction (%d threads x %d q) ===\n", n, kRysOuter);
  double base_rys = run_one("native double", k_rys_double, 0.0, true);
  run_one("df64_fast (~47b)", k_rys_df64, base_rys, false);
  run_one("tf64 (~71b)", k_rys_tf64, base_rys, false);

  CHECK_CUDA(cudaFree(d_in));
  CHECK_CUDA(cudaFree(d_out));
  return 0;
}
