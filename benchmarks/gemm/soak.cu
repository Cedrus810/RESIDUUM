// Stability: N x N x N calls back to back for some minutes, alternating between
// uniform data and phi = 2 (|A||B| windows). Every call is timed; clock, power,
// temperature and other processes are sampled once a second; every CHECK calls the
// output must equal the first one bit for bit. Usage: soak N MINUTES OUT_DIR
#include "../common/quiet_gpu.h"
#include "runtime/runtime.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <random>
#include <string>
using namespace residuum;
using namespace residuum::runtime;
#define OK(x)                                                                  \
  do {                                                                         \
    if (int rc_ = int(x)) {                                                    \
      fprintf(stderr, "%s:%d rc=%d: %s\n", __FILE__, __LINE__, rc_, #x);       \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)
static void fill(std::vector<double> &x, int64_t n, double phi, int seed) {
  std::vector<std::thread> pool;
  for (int w = 0; w < 20; ++w)
    pool.emplace_back([&, w] {
      for (int64_t j = w; j < n; j += 20) {
        std::mt19937_64 rng(uint64_t(seed) * 1000003 + uint64_t(j));
        std::uniform_real_distribution<double> u(-1, 1);
        std::normal_distribution<double> g;
        for (int64_t i = 0; i < n; ++i)
          x[size_t(j * n + i)] = phi > 0 ? u(rng) * .5 * std::exp(phi * g(rng)) : u(rng);
      }
    });
  for (auto &t : pool)
    t.join();
}
int main(int argc, char **argv) {
  const int64_t n = argc > 1 ? atoll(argv[1]) : 8192;
  const double minutes = argc > 2 ? atof(argv[2]) : 10;
  const std::string dir = argc > 3 ? argv[3] : ".";
  constexpr int kCheck = 200;
  const size_t e = size_t(n * n);
  double *X[2][2], *C, *ref[2];
  std::vector<double> host(e);
  for (int d : {0, 1}) {
    for (int w : {0, 1}) {
      fill(host, n, d ? 2 : 0, 2 * d + w + 1);
      OK(cudaMalloc(&X[d][w], e * 8));
      OK(cudaMemcpy(X[d][w], host.data(), e * 8, cudaMemcpyHostToDevice));
    }
    OK(cudaMalloc(&ref[d], e * 8));
  }
  OK(cudaMalloc(&C, e * 8));
  Handle *h;
  OK(create(&h));
  auto call = [&](int d, double *out) {
    OK(dgemm(h, nullptr, {}, 'N', 'N', n, n, n, 1, X[d][0], n, X[d][1], n, 0, out, n));
  };
  for (int d : {0, 1}) {
    call(d, ref[d]);
    Diagnostics g;
    OK(diagnostics(h, &g));
    printf("data %d: path %d s=%d strassen=%d windows=%u\n", d, int(g.path), g.plan.basis_s,
           g.plan.strassen, g.plan.windows);
  }
  size_t free0, free1, total;
  OK(cudaMemGetInfo(&free0, &total));
  FILE *calls = fopen((dir + "/soak_calls.csv").c_str(), "w"),
       *gpu = fopen((dir + "/soak_gpu.csv").c_str(), "w");
  if (!calls || !gpu)
    return fprintf(stderr, "cannot write to %s\n", dir.c_str()), 1;
  fprintf(calls, "second,data,ms\n");
  fprintf(gpu, "second,sm_mhz,watt,celsius,throttle,shared\n");
  gpu_shared(); // NVML up
  const auto t0 = std::chrono::steady_clock::now();
  auto now = [&] {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  };
  std::atomic<bool> stop{false};
  std::thread sampler([&] {
    nvmlDevice_t dev;
    nvmlDeviceGetHandleByIndex_v2(0, &dev);
    while (!stop) {
      unsigned mhz = 0, mw = 0, c = 0;
      unsigned long long why = 0;
      nvmlDeviceGetClockInfo(dev, NVML_CLOCK_SM, &mhz);
      nvmlDeviceGetPowerUsage(dev, &mw);
      nvmlDeviceGetTemperature(dev, NVML_TEMPERATURE_GPU, &c);
      nvmlDeviceGetCurrentClocksThrottleReasons(dev, &why);
      fprintf(gpu, "%.1f,%u,%.0f,%u,0x%llx,%d\n", now(), mhz, mw / 1000., c, why, gpu_shared());
      fflush(gpu);
      std::this_thread::sleep_for(std::chrono::seconds(1));
    }
  });
  cudaEvent_t a, b;
  OK(cudaEventCreate(&a));
  OK(cudaEventCreate(&b));
  std::vector<unsigned char> x(e * 8), y(e * 8);
  std::vector<float> ms[2];
  long checks = 0, wrong = 0, count = 0;
  while (now() < minutes * 60) {
    const int d = int(count & 1);
    float t;
    OK(cudaEventRecord(a));
    call(d, C);
    OK(cudaEventRecord(b));
    OK(cudaEventSynchronize(b));
    OK(cudaEventElapsedTime(&t, a, b));
    ms[d].push_back(t);
    fprintf(calls, "%.3f,%d,%.4f\n", now(), d, t);
    // Both data sets take turns at being checked.
    if (++count % (kCheck + 1) == 0) {
      OK(cudaMemcpy(x.data(), C, e * 8, cudaMemcpyDeviceToHost));
      OK(cudaMemcpy(y.data(), ref[d], e * 8, cudaMemcpyDeviceToHost));
      ++checks;
      if (std::memcmp(x.data(), y.data(), e * 8)) {
        ++wrong;
        printf("DIFFERENT OUTPUT at call %ld, %.1f s\n", count, now());
        fflush(stdout);
      }
    }
  }
  stop = true;
  sampler.join();
  fclose(calls);
  fclose(gpu);
  OK(cudaMemGetInfo(&free1, &total));
  for (int d : {0, 1}) {
    auto v = ms[d];
    const size_t q = v.size() / 10;
    auto med = [](std::vector<float> s) { std::sort(s.begin(), s.end()); return s[s.size() / 2]; };
    printf("data %d: %zu calls, median %.3f ms, first tenth %.3f, last tenth %.3f, max %.3f\n", d,
           v.size(), med(v), med({v.begin(), v.begin() + long(q)}), med({v.end() - long(q), v.end()}),
           *std::max_element(v.begin(), v.end()));
  }
  printf("%ld calls in %.0f s, %ld output checks, %ld different, free memory changed by %lld bytes\n",
         count, minutes * 60, checks, wrong, (long long)free1 - (long long)free0);
  OK(destroy(h));
  return wrong != 0;
}
