// The long-range part of STRATA on an N^3 mesh, three ways in FP32: cuBLAS with the full Hartley
// matrices as STRATA does it, cuFFT, and the folded kernels. Truth is the same operator in FP64.
#include "../../src/kernels/sm120/fp32/hartley_fold3.cuh"
#include "../../src/kernels/sm120/fp32/lines.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cublas_v2.h>
#include <cufft.h>
#include <functional>
#include <random>
#include <vector>
#define CHECK(call)                                                            \
  do {                                                                         \
    int err = int(call);                                                       \
    if (err) {                                                                 \
      fprintf(stderr, "%d %s: %d\n", __LINE__, #call, err);                    \
      exit(2);                                                                 \
    }                                                                          \
  } while (0)
using S = hartley::Shape<MESH, MODES>;
using L = lines::Shape<MESH, MODES>;
constexpr int N = S::N, C = S::C, M = S::M;
constexpr size_t N3 = size_t(N) * N * N;

template <class T> __global__ void scale(T *x, const T *g, int n) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x)
    x[i] *= g[i];
}
__global__ void scaleComplex(float2 *x, const float *g, int n) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x)
    x[i] = make_float2(x[i].x * g[i], x[i].y * g[i]);
}
template <class T> T *upload(const std::vector<T> &v) {
  T *p;
  CHECK(cudaMalloc(&p, v.size() * sizeof(T)));
  CHECK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
  return p;
}
template <class T> T *device(size_t n) {
  T *p;
  CHECK(cudaMalloc(&p, n * sizeof(T)));
  return p;
}
cublasHandle_t blas;
void gemm(int m, int n, int k, const float *a, const float *b, float *c) {
  const float one = 1, zero = 0;
  CHECK(cublasSgemm(blas, CUBLAS_OP_N, CUBLAS_OP_T, m, n, k, &one, a, m, b, n, &zero, c, m));
}
void gemm(int m, int n, int k, const double *a, const double *b, double *c) {
  const double one = 1, zero = 0;
  CHECK(cublasDgemm(blas, CUBLAS_OP_N, CUBLAS_OP_T, m, n, k, &one, a, m, b, n, &zero, c, m));
}
// Six products, each contracting the leading axis and rotating it to the back.
template <class T> struct Dense {
  T *f, *b, *g, *w[2];
  Dense(const std::vector<int> &mode, const std::function<double(int, int, int)> &green) {
    std::vector<T> F(size_t(N) * M), B(F.size()), G(size_t(M) * M * M);
    for (int j = 0; j < N; ++j)
      for (int i = 0; i < M; ++i) {
        const long t = long(j) * ((mode[i] + N) % N);
        const T v = T(hartley::cosine(int(t % N), N) + hartley::cosine(int((t + N - N / 4) % N), N));
        F[size_t(j) * M + i] = B[size_t(i) * N + j] = v; // row-major (in, out)
      }
    for (int x = 0; x < M; ++x)
      for (int y = 0; y < M; ++y)
        for (int z = 0; z < M; ++z)
          G[(size_t(x) * M + y) * M + z] = T(green(mode[x], mode[y], mode[z]));
    f = upload(F), b = upload(B), g = upload(G);
    for (auto &p : w)
      p = device<T>(size_t(N) * N * M);
  }
  void run(const T *in, T *out) {
    gemm(M, N * N, N, f, in, w[0]);
    gemm(M, N * M, N, f, w[0], w[1]);
    gemm(M, M * M, N, f, w[1], w[0]);
    scale<T><<<(M * M * M + 255) / 256, 256>>>(w[0], g, M * M * M);
    gemm(N, M * M, M, b, w[0], w[1]);
    gemm(N, N * M, M, b, w[1], w[0]);
    gemm(N, N * N, M, b, w[0], out);
  }
};

int main(int argc, char **argv) {
  const bool time = argc == 2 && !strcmp(argv[1], "--measure");
  CHECK(cublasCreate(&blas));
#if MESH <= 192
  CHECK(hartley::prepare<S>());
#endif
  // Smooth even Green function of a mesh Coulomb tail with sigma = 2 spacings, without the zero mode.
  auto green = [](int x, int y, int z) {
    const double k2 = std::pow(2 * hartley::pi / N, 2) * (double(x) * x + double(y) * y + double(z) * z);
    return k2 > 0 && std::max({std::abs(x), std::abs(y), std::abs(z)}) <= C
               ? 4 * hartley::pi * std::exp(-2 * k2) / k2 / N3 : 0.;
  };
  std::mt19937 gen(181);
  std::vector<double> q(N3, 0.);
  const int charges = int(N3 / 27);
  for (int i = 0; i < charges / 2 * 2; ++i)
    q[gen() % N3] += i & 1 ? 1 : -1;
  std::vector<float> qf(q.begin(), q.end());
  std::vector<int> high; // |m| from high to low, as in STRATA
  for (int m = C; m >= 0; --m) {
    high.push_back(m);
    if (m)
      high.push_back(-m);
  }
  std::vector<float> folded(size_t(C + 1) * (C + 1) * (C + 1)), half(size_t(N) * N * (N / 2 + 1));
  auto weight = [](int m) { return m ? 2. : 1.; };
  for (int x = 0; x <= C; ++x)
    for (int z = 0; z <= C; ++z)
      for (int y = 0; y <= C; ++y)
        folded[(size_t(x) * (C + 1) + z) * (C + 1) + y] =
            float(weight(x) * weight(y) * weight(z) * green(x, y, z));
  std::vector<float> padded(size_t(C + 1) * (N / 2 + 1) * (C + 1), 0.f);
  for (int x = 0; x <= C; ++x)
    for (int z = 0; z <= C; ++z)
      for (int y = 0; y <= C; ++y)
        padded[(size_t(x) * (N / 2 + 1) + z) * (C + 1) + y] = float(weight(x) * weight(y) * green(x, y, z) / 16);
  auto wrap = [](int i) { return std::min(i, N - i); };
  for (int x = 0; x < N; ++x)
    for (int y = 0; y < N; ++y)
      for (int z = 0; z <= N / 2; ++z)
        half[(size_t(x) * N + y) * (N / 2 + 1) + z] = float(green(wrap(x), wrap(y), z));
  const float *in = upload(qf), *g = upload(folded), *gh = upload(half), *gl = upload(padded);
  float *out = device<float>(N3), *work = device<float>(size_t(M) * N * (N + M));
  float2 *spectrum = device<float2>(half.size());
  Dense<float> dense(high, green);
  cufftHandle fwd, inv;
  CHECK(cufftPlan3d(&fwd, N, N, N, CUFFT_R2C));
  CHECK(cufftPlan3d(&inv, N, N, N, CUFFT_C2R));
  auto fft = [&] {
    CHECK(cufftExecR2C(fwd, const_cast<float *>(in), spectrum));
    scaleComplex<<<(int(half.size()) + 255) / 256, 256>>>(spectrum, gh, int(half.size()));
    CHECK(cufftExecC2R(inv, spectrum, out));
  };
  struct Way {
    const char *name;
    std::function<void()> run;
  };
  constexpr size_t plane = size_t(M) * N * N;
  float *a = work, *b = work + plane;
  using hartley::backward, hartley::convolve, hartley::forward, hartley::middle;
  std::vector<Way> ways = {
      {"cublas", [&] { dense.run(in, out); }},
      {"cufft", fft},
      {"folded", [&] { convolve<S>(in, out, work, g); }},
      {"lines", [&] { lines::convolve<L>(in, out, work, gl); }},
      {"fold3", [&] { hartley_fold3::convolve<S>(in, out, work, g); }},
      {"folded/x", [&] { forward<S><<<(N * N + 31) / 32, 128>>>(in, a, N * N, N * N); }},
      {"folded/y", [&] { forward<S><<<(M * N + 31) / 32, 128>>>(a, b, M * N, N); }},
      {"folded/z", [&] { middle<S><<<(M * M + 31) / 32, 128>>>(b, b, g); }},
      {"folded/y'", [&] { backward<S><<<(M * N + 31) / 32, 128>>>(b, a, M * N, N); }},
      {"folded/x'", [&] { backward<S><<<(N * N + 31) / 32, 128>>>(a, out, N * N, N * N); }},
      {"lines/x", [&] { lines::forward<L><<<(N * N + 63) / 64, 128>>>(in, a, N * N, N * N); }},
      {"lines/y", [&] { lines::forward<L><<<(M * N + 63) / 64, 128>>>(a, b, M * N, N); }},
      {"lines/z", [&] { lines::middle<L><<<(M * (C + 1) + 31) / 32, 128>>>(b, b, gl); }},
      {"lines/y'", [&] { lines::backward<L><<<(M * N + 63) / 64, 128>>>(b, a, M * N, N); }},
      {"lines/x'", [&] { lines::backward<L><<<(N * N + 63) / 64, 128>>>(a, out, N * N, N * N); }},
      {"fold3/x", [&] { hartley_fold3::forward<S><<<(N * N + 31) / 32, 192>>>(in, a, N * N, N * N); }},
      {"fold3/y", [&] { hartley_fold3::forward<S><<<(M * N + 31) / 32, 192>>>(a, b, M * N, N); }},
      {"fold3/z", [&] { hartley_fold3::middle<S><<<(M * M + 31) / 32, 192>>>(b, b, g); }},
      {"fold3/y'", [&] { hartley_fold3::backward<S><<<(M * N + 31) / 32, 192>>>(b, a, M * N, N); }},
      {"fold3/x'", [&] { hartley_fold3::backward<S><<<(N * N + 31) / 32, 192>>>(a, out, N * N, N * N); }}};
#if MESH <= 192
  ways.insert(ways.begin() + 3, {"loop", [&] { convolve<S, true>(in, out, work, g); }});
  ways.push_back({"loop/x", [&] { forward<S, true><<<(N * N + 31) / 32, 128>>>(in, a, N * N, N * N); }});
  ways.push_back({"loop/y", [&] { forward<S, true><<<(M * N + 31) / 32, 128>>>(a, b, M * N, N); }});
  ways.push_back({"loop/z", [&] { middle<S, true><<<(M * M + 31) / 32, 128>>>(b, b, g); }});
  ways.push_back({"loop/y'", [&] { backward<S, true><<<(M * N + 31) / 32, 128>>>(b, a, M * N, N); }});
  ways.push_back({"loop/x'", [&] { backward<S, true><<<(N * N + 31) / 32, 128>>>(a, out, N * N, N * N); }});
#endif
  const int check_count = (N <= 192) ? 6 : 5;
  if (!time) {
    Dense<double> exact(high, green);
    double *qd = upload(q), *truth = device<double>(N3);
    exact.run(qd, truth);
    std::vector<double> t(N3);
    CHECK(cudaMemcpy(t.data(), truth, N3 * 8, cudaMemcpyDeviceToHost));
    double norm = 0;
    for (double v : t)
      norm += v * v;
    int bad = 0;
    for (int i = 0; i < check_count; ++i) {
      CHECK(cudaMemset(out, 0x7f, N3 * 4));
      ways[i].run();
      CHECK(cudaGetLastError());
      std::vector<float> o(N3);
      CHECK(cudaMemcpy(o.data(), out, N3 * 4, cudaMemcpyDeviceToHost));
      double sum = 0, worst = 0;
      for (size_t k = 0; k < N3; ++k) {
        const double e = std::abs(o[k] - t[k]);
        sum += e * e;
        worst = std::max(worst, e);
      }
      const double rms = std::sqrt(sum / norm);
      printf("%d^3 modes %d %-8s rms error %.2e, max error / rms value %.2e\n", N, M, ways[i].name, rms,
             worst / std::sqrt(norm / N3));
      bad += !(rms < 1e-5); // a wrong operator is off by order one
    }
    return bad ? 3 : 0;
  }
  cudaEvent_t start, stop;
  CHECK(cudaEventCreate(&start));
  CHECK(cudaEventCreate(&stop));
  auto sample = [&](const Way &w, int repeat) {
    CHECK(cudaEventRecord(start));
    for (int r = 0; r < repeat; ++r)
      w.run();
    CHECK(cudaEventRecord(stop));
    CHECK(cudaEventSynchronize(stop));
    float ms;
    CHECK(cudaEventElapsedTime(&ms, start, stop));
    return ms;
  };
  std::vector<int> repeat;
  for (auto &w : ways) {
    sample(w, 5);
    repeat.push_back(std::max(5, int(5 * 25 / sample(w, 5))));
  }
  puts("mesh,modes,way,round,repeat,us");
  std::vector<int> order(ways.size());
  for (size_t i = 0; i < order.size(); ++i)
    order[i] = int(i);
  for (int round = 0; round < 23; ++round) {
    std::shuffle(order.begin(), order.end(), gen);
    for (int i : order) {
      // The launches before the sample let the clock settle on this kernel.
      sample(ways[i], repeat[i]);
      const double ms = sample(ways[i], repeat[i]);
      if (round >= 3)
        printf("%d,%d,%s,%d,%d,%.4f\n", N, M, ways[i].name, round - 3, repeat[i], 1e3 * ms / repeat[i]);
    }
  }
}
