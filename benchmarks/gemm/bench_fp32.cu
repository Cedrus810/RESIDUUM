// FP32 products, row-major: native SGEMM, six separate INT8 products of cuBLAS and the fused
// kernel of src/kernels/sm120/fp32, which must agree bit by bit.
//   bench_fp32 SHAPES.csv PROCESS [rounds]     CSV on stdout; PROCESS rotates the methods
// SHAPES.csv: name,op,M,N,K,source with a header; op NT: B is N x K, NN: B is K x N.
#include "blas/sgemm/sgemm.h"
#include "kernels/sm120/fp32/gemm_6x8.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cublas_v2.h>
#include <fstream>
#include <functional>
#include <random>
#include <sstream>
#include <string>
#include <vector>
using namespace residuum::sm120::fp32;
#define OK(x) do { if (int rc_ = int(x)) fprintf(stderr, "%s:%d rc=%d: %s\n", __FILE__, __LINE__, rc_, #x), exit(1); } while (0)
struct Shape {
  std::string name, op;
  int m, n, k;
};
static std::vector<Shape> shapes(const char *path) {
  std::ifstream in(path);
  if (!in)
    fprintf(stderr, "cannot read %s\n", path), exit(2);
  std::vector<Shape> all;
  std::string line, f[5];
  std::getline(in, line);
  while (std::getline(in, line)) {
    std::istringstream s(line);
    for (auto &x : f)
      std::getline(s, x, ',');
    all.push_back({f[0], f[1], std::stoi(f[2]), std::stoi(f[3]), std::stoi(f[4])});
  }
  return all;
}
__global__ void merge_kernel(const int32_t *__restrict__ P, const int32_t *__restrict__ ea, const int32_t *__restrict__ eb,
                             float *__restrict__ C, int m, int n) {
  const int64_t all = int64_t(m) * n, at = int64_t(blockIdx.x) * 256 + threadIdx.x;
  if (at >= all)
    return;
  const int64_t z = (int64_t(P[at]) << 16) + (int64_t(P[at + all]) << 8) + P[at + 2 * all];
  C[at] = ldexpf(float(z), ea[at / n] + eb[at % n] - 16);
}
template <class T> static T *device(size_t n) {
  T *p;
  OK(cudaMalloc(&p, n * sizeof(T)));
  return p;
}
int main(int argc, char **argv) {
  if (argc < 3)
    return fprintf(stderr, "bench_fp32 SHAPES.csv PROCESS [rounds]\n"), 2;
  const auto all = shapes(argv[1]);
  const int process = atoi(argv[2]), rounds = argc > 3 ? atoi(argv[3]) : 9;
  int64_t *sum = nullptr;
  size_t longest = 0, a = 0, b = 0, c = 0, ap = 0, bp = 0, m = 0, n = 0;
  for (auto &s : all) {
    a = std::max(a, size_t(s.m) * s.k), b = std::max(b, size_t(s.n) * s.k), c = std::max(c, size_t(s.m) * s.n);
    ap = std::max(ap, size_t(3 * s.m * pitch_of(s.k))), bp = std::max(bp, size_t(3 * s.n * pitch_of(s.k)));
    longest = std::max(longest, sum_bytes(s.m, s.n, s.k));
    m = std::max(m, size_t(s.m)), n = std::max(n, size_t(s.n));
  }
  auto *A = device<float>(a), *B = device<float>(b), *C = device<float>(c), *C6 = device<float>(c);
  auto *P = device<int32_t>(3 * c), *ea = device<int32_t>(m), *eb = device<int32_t>(n);
  auto *pa = device<int8_t>(ap), *pb = device<int8_t>(bp);
  if (longest)
    sum = device<int64_t>(longest / 8);
  auto *sa = device<Spread>(2), *sb = sa + 1;
  auto *scratch = device<Vector>(std::max(m, n));
  Spread *seen;
  OK(cudaMallocHost(&seen, 2 * sizeof(Spread)));
  std::vector<float> hA(a), hB(b);
  std::mt19937 rng(181);
  std::normal_distribution<float> g;
  for (auto *x : {&hA, &hB})
    for (float &v : *x)
      v = g(rng);
  OK(cudaMemcpy(A, hA.data(), a * 4, cudaMemcpyHostToDevice));
  OK(cudaMemcpy(B, hB.data(), b * 4, cudaMemcpyHostToDevice));
  cublasHandle_t h;
  int version = 0;
  OK(cublasCreate(&h));
  OK(cublasGetVersion(h, &version));
  OK(cublasSetMathMode(h, CUBLAS_DEFAULT_MATH));
  residuum::fp32::Handle *api;
  OK(create(&api));
  cudaEvent_t e0, e1;
  OK(cudaEventCreate(&e0));
  OK(cudaEventCreate(&e1));
  puts("cublas,process,name,op,M,N,K,method,round,reps,ms");
  for (auto &s : all) {
    const bool nt = s.op == "NT";
    const Sliced x{pa, ea, s.m, s.k, pitch_of(s.k)}, y{pb, eb, s.n, s.k, pitch_of(s.k)};
    const float one = 1, zero = 0;
    auto native = [&] {
      OK(cublasSgemm(h, nt ? CUBLAS_OP_T : CUBLAS_OP_N, CUBLAS_OP_N, s.n, s.m, s.k, &one, B, nt ? s.k : s.n, A, s.k, &zero, C, s.n));
    };
    auto pack_a = [&] { OK(pack(0, true, A, s.k, x, sa, scratch)); };
    auto pack_b = [&] { OK(pack(0, nt, B, nt ? s.k : s.n, y, sb, scratch)); };
    auto fused = [&](float *to) { OK(gemm(0, x, y, to, s.n, sum)); };
    auto separate = [&](float *to) {
      const int32_t alpha = 1;
      const int64_t each = int64_t(s.m) * s.n;
      for (int l = 0; l < 3; ++l)
        for (int i = 0; i <= l; ++i) {
          const int32_t beta = i > 0;
          OK(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, s.n, s.m, s.k, &alpha, pb + (l - i) * y.plane(), CUDA_R_8I, int(y.pitch),
                          pa + i * x.plane(), CUDA_R_8I, int(x.pitch), &beta, P + l * each, CUDA_R_32I, s.n,
                          CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }
      merge_kernel<<<unsigned((each + 255) / 256), 256>>>(P, ea, eb, to, s.m, s.n);
    };
    // The interface, with its decision and the wait for it.
    residuum::fp32::Prepared *w;
    OK(prepare(api, 0, nt ? "T" : "N", nt ? s.n : s.k, nt ? s.k : s.n, B, nt ? s.k : s.n, &w));
    auto prepared = [&] { OK(run_prepared(api, 0, nt ? 'T' : 'N', s.m, A, s.k, w, C, s.n)); };
    auto plain = [&] { OK(run(api, 0, nt ? 'T' : 'N', s.m, s.n, s.k, A, s.k, B, nt ? s.k : s.n, C, s.n)); };
    // The same bits, and how far both and the native result are from FP64 on 512 elements.
    pack_a(), pack_b(), fused(C), separate(C6);
    OK(cudaMemcpy(seen, sa, 2 * sizeof(Spread), cudaMemcpyDeviceToHost));
    if (s.k >= 512 && !accurate(seen[0], seen[1], s.k))
      return fprintf(stderr, "%s: normal data refused\n", s.name.c_str()), 1;
    std::vector<float> hC(size_t(s.m) * s.n), h6(hC.size());
    OK(cudaMemcpy(hC.data(), C, hC.size() * 4, cudaMemcpyDeviceToHost));
    OK(cudaMemcpy(h6.data(), C6, hC.size() * 4, cudaMemcpyDeviceToHost));
    // Six separate products overflow INT32 where the kernel cuts K, if the data are bad enough; these are not.
    if (std::memcmp(hC.data(), h6.data(), hC.size() * 4))
      return fprintf(stderr, "%s: the fused kernel differs from six separate products\n", s.name.c_str()), 1;
    native();
    OK(cudaMemcpy(h6.data(), C, hC.size() * 4, cudaMemcpyDeviceToHost));
    std::vector<float> h32(hC.size());
    OK(cublasSetMathMode(h, CUBLAS_TF32_TENSOR_OP_MATH));
    native();
    OK(cublasSetMathMode(h, CUBLAS_DEFAULT_MATH));
    OK(cudaMemcpy(h32.data(), C, hC.size() * 4, cudaMemcpyDeviceToHost));
    double ours = 0, theirs = 0, single = 0, size = 0;
    for (int q = 0; q < 512; ++q) {
      const int i = int(rng() % unsigned(s.m)), j = int(rng() % unsigned(s.n));
      double exact = 0;
      for (int t = 0; t < s.k; ++t)
        exact += double(hA[size_t(i) * s.k + t]) * hB[nt ? size_t(j) * s.k + t : size_t(t) * s.n + j];
      const size_t at = size_t(i) * s.n + j;
      ours += std::pow(hC[at] - exact, 2), theirs += std::pow(h6[at] - exact, 2), single += std::pow(h32[at] - exact, 2), size += exact * exact;
    }
    fprintf(stderr, "%s: same bits as six products; relative RMS error %.2e, native %.2e, TF32 %.2e\n", s.name.c_str(),
            std::sqrt(ours / size), std::sqrt(theirs / size), std::sqrt(single / size));
    const std::vector<std::pair<const char *, std::function<void()>>> methods{
        {"native", native},
        {"tf32", [&] { // one pass of TF32 on the Tensor Cores, much less accurate
           OK(cublasSetMathMode(h, CUBLAS_TF32_TENSOR_OP_MATH));
           native();
           OK(cublasSetMathMode(h, CUBLAS_DEFAULT_MATH));
         }},
        {"separate_prepared", [&] { pack_a(), separate(C); }},
        {"fused_prepared", [&] { pack_a(), fused(C); }},
        {"fused", [&] { pack_a(), pack_b(), fused(C); }},
        {"interface_prepared", prepared},
        {"interface", plain},
        {"kernel", [&] { fused(C); }},
        {"pack_a", pack_a}};
    for (size_t q = 0; q < methods.size(); ++q) {
      auto &[name, call] = methods[(q + size_t(process) * 2) % methods.size()];
      auto time = [&](int reps) {
        float ms = 0;
        OK(cudaEventRecord(e0));
        for (int r = 0; r < reps; ++r)
          call();
        OK(cudaEventRecord(e1));
        OK(cudaEventSynchronize(e1));
        OK(cudaEventElapsedTime(&ms, e0, e1));
        return double(ms) / reps;
      };
      time(2);
      const int reps = int(std::clamp(20 / time(3), 1., 400.));
      for (int r = 0; r < rounds; ++r)
        printf("%d,%d,%s,%s,%d,%d,%d,%s,%d,%d,%.6f\n", version, process, s.name.c_str(), s.op.c_str(), s.m, s.n, s.k, name, r,
               reps, time(reps));
      fflush(stdout);
    }
    OK(destroy(w));
  }
}
