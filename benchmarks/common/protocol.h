#pragma once
// Timing rules of docs/bench_protocol.md section 3. Link with -lnvidia-ml -lcublas.
#include "quiet_gpu.h"
#include <cublas_v2.h>
#include <functional>
#include <string>
namespace protocol {
// Keeps the GPU busy with 8192^3 products of cuBLAS FP64 emulation, whose own state is
// freed again. Throttling settles within about 90 s (soak_calls.csv of the M2 gates).
class Heater {
public:
  explicit Heater(double seconds) : seconds_(seconds) {}
  bool run() const { // false: CUDA or cuBLAS failed
    if (seconds_ <= 0)
      return true;
    constexpr int n = 8192;
    const size_t bytes = size_t(n) * n * 8;
    cublasHandle_t h;
    double *x = nullptr, *y = nullptr;
    if (cublasCreate(&h))
      return false;
    bool ok = !cublasSetMathMode(h, CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH) &&
              !cublasSetEmulationStrategy(h, CUBLAS_EMULATION_STRATEGY_EAGER) &&
              !cudaMalloc(&x, bytes) && !cudaMalloc(&y, bytes);
    if (ok) {
      std::vector<double> host(size_t(n) * n);
      uint64_t s = 1;
      for (double &v : host) // any values in [0.5, 1) will do
        s = s * 6364136223846793005ull + 1442695040888963407ull,
        v = .5 + double(s >> 12) * 0x1p-53;
      ok = !cudaMemcpy(x, host.data(), bytes, cudaMemcpyHostToDevice);
    }
    const double one = 1, zero = 0;
    const auto start = std::chrono::steady_clock::now();
    while (ok && std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() <
                     seconds_)
      ok = !cublasDgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one, x, n, x, n, &zero, y, n) &&
           !cudaDeviceSynchronize();
    cudaFree(x), cudaFree(y), cublasDestroy(h);
    return ok;
  }

private:
  double seconds_;
};
inline void wait_quiet() {
  while (gpu_shared())
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
}
// Heats until no other process has interfered.
inline bool heat(const Heater &h) {
  for (;;) {
    wait_quiet();
    if (!h.run())
      return false;
    if (!gpu_shared())
      return true;
    fprintf(stderr, "GPU shared while heating, repeated\n");
  }
}
// Repeats timed() until no other process was there before and after it, and heats the GPU
// again after every interruption.
template <class F> auto on_warm_gpu(const Heater &h, F &&timed) {
  for (;;) {
    if (gpu_shared()) {
      fprintf(stderr, "GPU shared, heating again\n");
      if (!heat(h))
        fprintf(stderr, "heating failed\n"), exit(1);
    }
    auto result = timed();
    if (!gpu_shared())
      return result;
    fprintf(stderr, "GPU shared, timing repeated\n");
  }
}
// "13.8.0"
inline std::string cublas_version(cublasHandle_t h) {
  int v = 0;
  if (cublasGetVersion(h, &v))
    return "unknown";
  return std::to_string(v / 10000) + "." + std::to_string(v / 100 % 100) + "." +
         std::to_string(v % 100);
}
constexpr int kBitsNotWritten = -99, kBitsFailed = -98;
// One extra, untimed call that asks cuBLAS how many mantissa bits its emulation kept
// (-1: no emulation, by the description of the cuBLASLt attribute of the same purpose).
inline int mantissa_bits(cublasHandle_t h, const std::function<int()> &call) {
  int bits = kBitsNotWritten, *at = nullptr;
  if (cudaMalloc(&at, sizeof bits) || cudaMemcpy(at, &bits, sizeof bits, cudaMemcpyHostToDevice))
    return kBitsFailed;
  if (cublasSetFixedPointEmulationMantissaBitCountPointer(h, at) || call() ||
      cudaDeviceSynchronize() || cudaMemcpy(&bits, at, sizeof bits, cudaMemcpyDeviceToHost))
    bits = kBitsFailed;
  cublasSetFixedPointEmulationMantissaBitCountPointer(h, nullptr);
  cudaFree(at);
  return bits;
}
inline std::string bits_text(int bits) {
  return bits == kBitsNotWritten ? "not written" : bits == kBitsFailed ? "failed" : std::to_string(bits);
}
} // namespace protocol
