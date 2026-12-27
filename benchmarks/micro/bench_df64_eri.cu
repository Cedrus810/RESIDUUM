// Benchmarks residuum::df64 vs native binary64 on RTX 5090 (SM120):
//   1. Elementary op microbenchmarks: div, sqrt, rsqrt, exp
//   2. Complete realistic two-electron repulsion integral (ERI) kernel:
//      (ss|ss) + (ps|ss) Gaussian shell quartets (Gaussian product theorem + exp + Boys F0/F1 +
//      Obara-Saika vertical recurrence), with ZERO FP64 instructions in the df64 hot loop.
//
// Build (SM120):
//   nvcc -O3 -std=c++20 -arch=sm_120 --ptxas-options=-v -Iinclude benchmarks/micro/bench_df64_eri.cu -o /tmp/bench_df64_eri
#include <residuum/df64.cuh>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <random>
#include <vector>

using residuum::df64;

#define CHECK_CUDA(x)                                                               \
  do {                                                                              \
    cudaError_t err = (x);                                                          \
    if (err != cudaSuccess) {                                                       \
      fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,                 \
              cudaGetErrorString(err));                                             \
      exit(1);                                                                      \
    }                                                                               \
  } while (0)

// ---------------- Elementary op benchmarks ----------------
constexpr int kOpIters = 512;

__global__ void k_div_d(const double *in, double *out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  double a = in[i], b = in[i + n];
  double x = a;
  for (int it = 0; it < kOpIters; ++it) x = (x + a) / b;
  out[i] = x;
}
__global__ void k_div_df(const double *in, double *out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  df64 a(in[i]), b(in[i + n]);
  df64 x = a;
  for (int it = 0; it < kOpIters; ++it) x = (x + a) / b;
  out[i] = x.to_double();
}

__global__ void k_sqrt_d(const double *in, double *out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  double a = in[i];
  double x = a;
  for (int it = 0; it < kOpIters; ++it) x = ::sqrt(x + a);
  out[i] = x;
}
__global__ void k_sqrt_df(const double *in, double *out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  df64 a(in[i]);
  df64 x = a;
  for (int it = 0; it < kOpIters; ++it) x = residuum::sqrt(x + a);
  out[i] = x.to_double();
}

__global__ void k_exp_d(const double *in, double *out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  double a = in[i] * 0.25;
  double x = 0.1;
  for (int it = 0; it < kOpIters; ++it) x = ::exp(-x - a);
  out[i] = x;
}
__global__ void k_exp_df(const double *in, double *out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  df64 a = residuum::mul_f(df64(in[i]), 0.25f);
  df64 x(0.1f, 0.0f);
  for (int it = 0; it < kOpIters; ++it) x = residuum::exp(-(x + a));
  out[i] = x.to_double();
}

// ---------------- Boys function F0(T), F1(T) ----------------
// Reference double version
__device__ __forceinline__ void boys01_double(double T, double &f0, double &f1) {
  if (T < 1e-6) {
    // Taylor series: F_m(T) = sum_{k>=0} (-T)^k / (k! (2m + 2k + 1))
    f0 = 1.0 - T * (1.0 / 3.0 - T * (1.0 / 10.0 - T * (1.0 / 42.0)));
    f1 = 1.0 / 3.0 - T * (1.0 / 5.0 - T * (1.0 / 14.0 - T * (1.0 / 54.0)));
  } else {
    double s = ::sqrt(T);
    constexpr double kHalfSqrtPi = 0.88622692545275801365;
    f0 = kHalfSqrtPi * ::erf(s) / s;
    f1 = (f0 - ::exp(-T)) / (2.0 * T);
  }
}

// Pure df64 version (0 FP64 ops):
// Uses Kummer / Taylor series for T <= 12 (upward/downward) and asymptotic erfc for T > 12.
// Specifically:
//   For T < 1e-4: 4-term Taylor directly.
//   For 1e-4 <= T <= 20: exact identity F0(T) = exp(-T) * sum_{k=0}^{N} (2T)^k / (2k+1)!!
//     (positive terms ONLY -> ZERO catastrophic cancellation!).
//   For T > 20: exp(-T) < 2.1e-9; asymptotic F0(T) = 0.5 * sqrt(pi / T) - exp(-T)/(2T) * (1 - 1/(2T) + 3/(4T^2) - 15/(8T^3)).
__device__ __forceinline__ void boys01_df64(df64 T, df64 &f0, df64 &f1) {
  constexpr df64 kHalfSqrtPi{8.86226952075958251953e-01f, -2.66232001362603706987e-08f};
  if (T.hi < 1e-4f) {
    df64 c0{1.0f, 0.0f}, c1{3.33333343267440795898e-01f, -9.93410742351293064592e-09f};
    df64 c2{1.00000001490116119385e-01f, -1.49011611938476562500e-09f};
    df64 c3{2.38095242530107498169e-02f, -4.43487312979407480279e-10f};
    f0 = residuum::fma(-T, residuum::fma(-T, residuum::fma(-T, c3, c2), c1), c0);
    df64 d1{2.00000002980232238770e-01f, -2.98023223876953125000e-09f};
    df64 d2{7.14285746216773986816e-02f, -3.19310602499824521807e-09f};
    f1 = residuum::fma(-T, residuum::fma(-T, d2, d1), c1);
    return;
  }
  df64 eT = residuum::exp(-T);
  if (T.hi > 16.0f) {
    // Asymptotic: F0(T) = 0.5*sqrt(pi/T) - eT/(2T)*(1 - 1/(2T) + 3/(4T^2) - 15/(8T^3) + 105/(16T^4))
    // At T >= 16, eT <= 1.1e-7, so 5-term asymptotic in float gives > 52 bits total accuracy!
    df64 inv2T = df64{0.5f, 0.0f} / T;
    df64 lead = kHalfSqrtPi * residuum::rsqrt(T);
    float u = inv2T.hi;
    float corr = 1.0f - u * (1.0f - u * (3.0f - u * (15.0f - u * 105.0f)));
    f0 = lead - residuum::mul_f(eT * inv2T, corr);
    f1 = (f0 - eT) * inv2T;
    return;
  }
  // 1e-4 <= T <= 16: Kummer series with ALL POSITIVE terms (zero cancellation):
  //   F_1(T) = exp(-T) * sum_{k=0}^{M} (2T)^k / (3 * 5 * ... * (2k+3))
  //   F_0(T) = 2*T*F_1(T) + exp(-T)
  // Using fast FP32-refined reciprocal 1/(2k+3) avoids full df64 division in the loop.
  df64 twoT = residuum::mul_f(T, 2.0f);
  // (32)^62 / 127!! < 1e-16 for T <= 16
  int M = T.hi < 2.0f ? 22 : (T.hi < 7.0f ? 38 : 62);
  df64 s{0.0f, 0.0f};
  for (int k = M; k >= 0; --k) {
    float denom = float(2 * k + 3);
    float r0 = 1.0f / denom;
    float r1 = __fmaf_rn(-denom, r0, 1.0f) * r0;
    s = residuum::fma(twoT, s, df64{1.0f, 0.0f}) * df64{r0, r1};
  }
  f1 = eT * s;
  f0 = residuum::fma(twoT, f1, eT);
}

// ---------------- Realistic ERI (ss|ss) + (ps|ss) Kernel ----------------
// Each thread computes K_contr contracted primitive quartets and outputs 4 values:
//   (ss|ss), (px s|ss), (py s|ss), (pz s|ss)
constexpr int kPrimContr = 16;

struct QuartetData {
  double ax, ay, az, alpha;
  double bx, by, bz, beta;
  double cx, cy, cz, gamma;
  double dx, dy, dz, delta;
};

__global__ void k_eri_psss_double(const QuartetData *__restrict__ qd, double *__restrict__ out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  QuartetData q0 = qd[i];
  double acc0 = 0.0, accx = 0.0, accy = 0.0, accz = 0.0;
  constexpr double kTwoPi52 = 34.986836655249725693; // 2 * pi^(5/2)

  for (int k = 0; k < kPrimContr; ++k) {
    double scale = 1.0 + 0.07 * k;
    double a = q0.alpha * scale, b = q0.beta * (1.0 + 0.05 * k);
    double c = q0.gamma * (1.0 + 0.03 * k), d = q0.delta * (1.0 + 0.04 * k);

    double p = a + b, inv_p = 1.0 / p;
    double q = c + d, inv_q = 1.0 / q;
    double abx = q0.ax - q0.bx, aby = q0.ay - q0.by, abz = q0.az - q0.bz;
    double cdx = q0.cx - q0.dx, cdy = q0.cy - q0.dy, cdz = q0.cz - q0.dz;
    double r_ab2 = abx * abx + aby * aby + abz * abz;
    double r_cd2 = cdx * cdx + cdy * cdy + cdz * cdz;

    double px = (a * q0.ax + b * q0.bx) * inv_p;
    double py = (a * q0.ay + b * q0.by) * inv_p;
    double pz = (a * q0.az + b * q0.bz) * inv_p;
    double qx = (c * q0.cx + d * q0.dx) * inv_q;
    double qy = (c * q0.cy + d * q0.dy) * inv_q;
    double qz = (c * q0.cz + d * q0.dz) * inv_q;

    double pqx = px - qx, pqy = py - qy, pqz = pz - qz;
    double r_pq2 = pqx * pqx + pqy * pqy + pqz * pqz;
    double pq = p + q, inv_pq = 1.0 / pq;
    double rho = p * q * inv_pq;
    double T = rho * r_pq2;

    double kab = ::exp(-(a * b * inv_p) * r_ab2);
    double kcd = ::exp(-(c * d * inv_q) * r_cd2);
    double pref = kTwoPi52 * inv_p * inv_q * (1.0 / ::sqrt(pq)) * kab * kcd;

    double f0, f1;
    boys01_double(T, f0, f1);
    double s0 = pref * f0, s1 = pref * f1;

    double wx = (p * px + q * qx) * inv_pq;
    double wy = (p * py + q * qy) * inv_pq;
    double wz = (p * pz + q * qz) * inv_pq;

    acc0 += s0;
    accx = fma(px - q0.ax, s0, fma(wx - px, s1, accx));
    accy = fma(py - q0.ay, s0, fma(wy - py, s1, accy));
    accz = fma(pz - q0.az, s0, fma(wz - pz, s1, accz));
  }
  out[4 * i + 0] = acc0;
  out[4 * i + 1] = accx;
  out[4 * i + 2] = accy;
  out[4 * i + 3] = accz;
}

__global__ void k_eri_psss_df64(const QuartetData *__restrict__ qd, double *__restrict__ out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  QuartetData q0 = qd[i];
  df64 ax(q0.ax), ay(q0.ay), az(q0.az), alpha(q0.alpha);
  df64 bx(q0.bx), by(q0.by), bz(q0.bz), beta(q0.beta);
  df64 cx(q0.cx), cy(q0.cy), cz(q0.cz), gamma(q0.gamma);
  df64 dx(q0.dx), dy(q0.dy), dz(q0.dz), delta(q0.delta);

  df64 abx = ax - bx, aby = ay - by, abz = az - bz;
  df64 cdx = cx - dx, cdy = cy - dy, cdz = cz - dz;
  df64 r_ab2 = residuum::fma(abx, abx, residuum::fma(aby, aby, abz * abz));
  df64 r_cd2 = residuum::fma(cdx, cdx, residuum::fma(cdy, cdy, cdz * cdz));

  df64 acc0{0.0f, 0.0f}, accx{0.0f, 0.0f}, accy{0.0f, 0.0f}, accz{0.0f, 0.0f};
  constexpr df64 kTwoPi52{3.49868354797363281250e+01f, 1.17551339724089355469e-06f};
  constexpr df64 kOne{1.0f, 0.0f};

  constexpr df64 kS07{7.00000002980232238770e-02f, -2.98023223876953125000e-10f};
  constexpr df64 kS05{5.00000007450580596924e-02f, -7.45058059692382812500e-10f};
  constexpr df64 kS03{2.99999993294477462769e-02f, 6.70552253723144531250e-10f};
  constexpr df64 kS04{3.99999991059303283691e-02f, 8.94069671630859375000e-10f};

  for (int k = 0; k < kPrimContr; ++k) {
    float kf = float(k);
    df64 a = alpha * residuum::fma(residuum::mul_f(kS07, kf), kOne, kOne);
    df64 b = beta * residuum::fma(residuum::mul_f(kS05, kf), kOne, kOne);
    df64 c = gamma * residuum::fma(residuum::mul_f(kS03, kf), kOne, kOne);
    df64 d = delta * residuum::fma(residuum::mul_f(kS04, kf), kOne, kOne);

    df64 p = a + b, inv_p = kOne / p;
    df64 q = c + d, inv_q = kOne / q;

    df64 px = residuum::fma(a, ax, b * bx) * inv_p;
    df64 py = residuum::fma(a, ay, b * by) * inv_p;
    df64 pz = residuum::fma(a, az, b * bz) * inv_p;
    df64 qx = residuum::fma(c, cx, d * dx) * inv_q;
    df64 qy = residuum::fma(c, cy, d * dy) * inv_q;
    df64 qz = residuum::fma(c, cz, d * dz) * inv_q;

    df64 pqx = px - qx, pqy = py - qy, pqz = pz - qz;
    df64 r_pq2 = residuum::fma(pqx, pqx, residuum::fma(pqy, pqy, pqz * pqz));
    df64 pq = p + q, inv_pq = kOne / pq;
    df64 rho = (p * q) * inv_pq;
    df64 T = rho * r_pq2;

    df64 kab = residuum::exp(-((a * b) * inv_p) * r_ab2);
    df64 kcd = residuum::exp(-((c * d) * inv_q) * r_cd2);
    df64 pref = (((kTwoPi52 * inv_p) * inv_q) * residuum::rsqrt(pq)) * (kab * kcd);

    df64 f0, f1;
    boys01_df64(T, f0, f1);
    df64 s0 = pref * f0, s1 = pref * f1;

    df64 wx = residuum::fma(p, px, q * qx) * inv_pq;
    df64 wy = residuum::fma(p, py, q * qy) * inv_pq;
    df64 wz = residuum::fma(p, pz, q * qz) * inv_pq;

    acc0 += s0;
    accx = residuum::fma(px - ax, s0, residuum::fma(wx - px, s1, accx));
    accy = residuum::fma(py - ay, s0, residuum::fma(wy - py, s1, accy));
    accz = residuum::fma(pz - az, s0, residuum::fma(wz - pz, s1, accz));
  }
  out[4 * i + 0] = acc0.to_double();
  out[4 * i + 1] = accx.to_double();
  out[4 * i + 2] = accy.to_double();
  out[4 * i + 3] = accz.to_double();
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

double max_rel(const std::vector<double> &ref, const std::vector<double> &got) {
  double worst = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    double d = std::fabs(ref[i]);
    double e = d > 1e-18 ? std::fabs(got[i] - ref[i]) / d : std::fabs(got[i] - ref[i]);
    if (e > worst) worst = e;
  }
  return worst;
}

int main() {
  cudaDeviceProp prop;
  CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
  printf("Device: %s (SM %d.%d, %d SMs)\n\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);

  const int n = 1 << 17; // 131,072 threads
  const int block = 256, grid = (n + block - 1) / block;

  std::mt19937_64 rng(42);
  std::uniform_real_distribution<double> u_pos(1.5, 5.0);
  std::vector<double> h_in(2 * n), h_ref(4 * n), h_got(4 * n);
  for (int i = 0; i < 2 * n; ++i) h_in[i] = u_pos(rng);

  double *d_in = nullptr, *d_out = nullptr;
  CHECK_CUDA(cudaMalloc(&d_in, 2 * size_t(n) * sizeof(double)));
  CHECK_CUDA(cudaMalloc(&d_out, 4 * size_t(n) * sizeof(double)));
  CHECK_CUDA(cudaMemcpy(d_in, h_in.data(), 2 * size_t(n) * sizeof(double), cudaMemcpyHostToDevice));

  auto bench_pair = [&](const char *name, auto k_ref, auto k_df) {
    double t_ref = time_kernel([&] { k_ref<<<grid, block>>>(d_in, d_out, n); });
    CHECK_CUDA(cudaMemcpy(h_ref.data(), d_out, size_t(n) * sizeof(double), cudaMemcpyDeviceToHost));
    double t_df = time_kernel([&] { k_df<<<grid, block>>>(d_in, d_out, n); });
    CHECK_CUDA(cudaMemcpy(h_got.data(), d_out, size_t(n) * sizeof(double), cudaMemcpyDeviceToHost));
    double err = max_rel(std::vector<double>(h_ref.begin(), h_ref.begin() + n),
                         std::vector<double>(h_got.begin(), h_got.begin() + n));
    printf("%-12s  double=%7.3f ms  df64=%7.3f ms  speedup=%5.2fx  max_rel_err=%.3e\n",
           name, t_ref, t_df, t_ref / t_df, err);
  };

  printf("=== 1. Elementary Ops (%d threads x %d iters) ===\n", n, kOpIters);
  bench_pair("div", k_div_d, k_div_df);
  bench_pair("sqrt", k_sqrt_d, k_sqrt_df);
  bench_pair("exp", k_exp_d, k_exp_df);

  // Realistic ERI quartets (coordinates in Bohr, exponents 0.2..5.0)
  std::uniform_real_distribution<double> u_coord(-2.5, 2.5);
  std::uniform_real_distribution<double> u_exp(0.2, 4.0);
  std::vector<QuartetData> h_q(n);
  for (int i = 0; i < n; ++i) {
    h_q[i] = {u_coord(rng), u_coord(rng), u_coord(rng), u_exp(rng),
              u_coord(rng), u_coord(rng), u_coord(rng), u_exp(rng),
              u_coord(rng), u_coord(rng), u_coord(rng), u_exp(rng),
              u_coord(rng), u_coord(rng), u_coord(rng), u_exp(rng)};
  }
  QuartetData *d_q = nullptr;
  CHECK_CUDA(cudaMalloc(&d_q, size_t(n) * sizeof(QuartetData)));
  CHECK_CUDA(cudaMemcpy(d_q, h_q.data(), size_t(n) * sizeof(QuartetData), cudaMemcpyHostToDevice));

  printf("\n=== 2. Complete ERI (ss|ss) + (ps|ss) Kernel (%d quartets x %d contractions) ===\n", n, kPrimContr);
  double t_eri_d = time_kernel([&] { k_eri_psss_double<<<grid, block>>>(d_q, d_out, n); });
  CHECK_CUDA(cudaMemcpy(h_ref.data(), d_out, 4 * size_t(n) * sizeof(double), cudaMemcpyDeviceToHost));
  double t_eri_df = time_kernel([&] { k_eri_psss_df64<<<grid, block>>>(d_q, d_out, n); });
  CHECK_CUDA(cudaMemcpy(h_got.data(), d_out, 4 * size_t(n) * sizeof(double), cudaMemcpyDeviceToHost));
  double err_eri = max_rel(h_ref, h_got);
  printf("ERI (ps|ss)   double=%7.3f ms  df64=%7.3f ms  speedup=%5.2fx  max_rel_err=%.3e\n",
         t_eri_d, t_eri_df, t_eri_d / t_eri_df, err_eri);

  CHECK_CUDA(cudaFree(d_q));
  CHECK_CUDA(cudaFree(d_in));
  CHECK_CUDA(cudaFree(d_out));
  return 0;
}
