// Native SGEMM rates of real FP32 shapes: the six products of STRATA's tail on an n^3 mesh with m
// kept modes per axis, and squares for reference. Row-major C(rest,out) = X(in,rest)^T H(in,out),
// written as column-major C^T = H^T X.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <random>
#include <string>
#include <vector>
#define CHECK(call)                                                            \
  do {                                                                         \
    int err = int(call);                                                       \
    if (err) {                                                                 \
      fprintf(stderr, "%d %s: %d\n", __LINE__, #call, err);                    \
      exit(2);                                                                 \
    }                                                                          \
  } while (0)
struct Product {
  int out, rest, in;
  double flop() const { return 2. * out * rest * in; }
};
struct Case {
  std::string name;
  std::vector<Product> products;
  int repeat = 1;
};
int main(int argc, char **argv) {
  const bool check = argc == 2 && !strcmp(argv[1], "--check");
  const bool quick = argc == 2 && !strcmp(argv[1], "--quick");
  std::vector<Case> cases;
  auto tail = [&](int n, int m) {
    std::vector<Product> p = {{m, n * n, n}, {m, n * m, n}, {m, m * m, n},
                              {n, m * m, m}, {n, m * n, m}, {n, n * n, m}};
    std::string name = "tail" + std::to_string(n) + "_" + std::to_string(m);
    cases.push_back({name, p});
    for (int i = 0; i < 6; ++i)
      cases.push_back({name + "_" + std::to_string(i), {p[i]}});
  };
  tail(96, 81);
  if (!check) {
    tail(128, 119);
    tail(192, 159);
    for (int n : {2048, 4096, 8192})
      cases.push_back({"square" + std::to_string(n), {{n, n, n}}});
  }
  size_t size = 0;
  for (auto &c : cases)
    for (auto &p : c.products)
      size = std::max({size, size_t(p.in) * p.rest, size_t(p.out) * p.rest,
                       size_t(p.in) * p.out});
  std::mt19937 gen(181);
  std::vector<float> host(size);
  for (auto &v : host)
    v = gen() * 0x1p-31f - 1;
  float *h, *x[2];
  for (float **p : {&h, &x[0], &x[1]}) {
    CHECK(cudaMalloc(p, size * 4));
    CHECK(cudaMemcpy(*p, host.data(), size * 4, cudaMemcpyHostToDevice));
  }
  cublasHandle_t handle;
  CHECK(cublasCreate(&handle));
  CHECK(cublasSetMathMode(handle, CUBLAS_DEFAULT_MATH));
  int version;
  CHECK(cublasGetVersion(handle, &version));
  cudaEvent_t start, stop;
  CHECK(cudaEventCreate(&start));
  CHECK(cudaEventCreate(&stop));
  const float one = 1, zero = 0;
  // Always the same input: chained random products would overflow.
  auto run = [&](const Case &c) {
    CHECK(cudaEventRecord(start));
    for (int r = 0; r < c.repeat; ++r)
      for (size_t i = 0; i < c.products.size(); ++i) {
        auto p = c.products[i];
        CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_T, p.out, p.rest, p.in,
                          &one, h, p.out, x[0], p.rest, &zero, x[1], p.out));
      }
    CHECK(cudaEventRecord(stop));
    CHECK(cudaEventSynchronize(stop));
    float ms;
    CHECK(cudaEventElapsedTime(&ms, start, stop));
    return ms;
  };
  if (check) {
    const Product p = cases[1].products[0];
    run(cases[1]);
    std::vector<float> got(size_t(p.out) * p.rest);
    CHECK(cudaMemcpy(got.data(), x[1], got.size() * 4, cudaMemcpyDeviceToHost));
    double worst = 0;
    for (int j = 0; j < p.rest; j += 97)
      for (int i = 0; i < p.out; ++i) {
        double s = 0, scale = 0;
        for (int k = 0; k < p.in; ++k) {
          double t = double(host[i + size_t(k) * p.out]) * host[j + size_t(k) * p.rest];
          s += t;
          scale += std::abs(t);
        }
        worst = std::max(worst, std::abs(got[i + size_t(j) * p.out] - s) / scale);
      }
    printf("cublas %d, layout check, worst error / |A||B| %.2e\n", version, worst);
    return worst < 1e-5 ? 0 : 3; // a wrong layout is off by order one
  }
  for (int pass = 0; pass < 2; ++pass)
    for (auto &c : cases)
      c.repeat = std::max(1, int(c.repeat * 30 / run(c)));
  puts("cublas,case,round,repeat,flop,ms");
  for (int round = 0; round < (quick ? 2 : 20); ++round)
    for (auto &c : cases) {
      double flop = 0;
      for (auto &p : c.products)
        flop += p.flop();
      double ms = run(c);
      printf("%d,%s,%d,%d,%.0f,%.6f\n", version, c.name.c_str(), round, c.repeat,
             flop * c.repeat, ms);
    }
}
