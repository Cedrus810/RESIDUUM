// Diagnostic for C0 B1: same access pattern as benchmarks/micro bandwidth<Mode>,
// swept over array size to expose L2 residency. Not part of the benchmark suite.
#include <algorithm>
#include <cstdio>
#include <cuda_runtime.h>
#include <vector>
template <int Mode>
__global__ void bandwidth(const unsigned *src, unsigned *dst, long n, int passes) {
  long id = blockIdx.x * long(blockDim.x) + threadIdx.x;
  long stride = long(blockDim.x) * gridDim.x;
  unsigned sums[4] = {};
  for (int j = 0; j < passes; ++j)
    for (long i = id; i < n; i += 4 * stride)
#pragma unroll
      for (int l = 0; l < 4; ++l) {
        long pos = i + l * stride;
        if (pos >= n) continue;
        unsigned x = unsigned(pos) + unsigned(j);
        if constexpr (Mode != 1)
          asm volatile("ld.global.cg.u32 %0,[%1];" : "=r"(x) : "l"(src + pos) : "memory");
        if constexpr (Mode == 0) sums[l] += x;
        else asm volatile("st.global.wb.u32 [%0],%1;" ::"l"(dst + pos), "r"(x) : "memory");
      }
  if constexpr (Mode == 0) dst[id] = sums[0] + sums[1] + sums[2] + sums[3];
}
int main() {
  cudaDeviceProp p{};
  cudaGetDeviceProperties(&p, 0);
  printf("l2CacheSize_bytes %d sms %d\n", p.l2CacheSize, p.multiProcessorCount);
  const int threads = 256; int per_sm = 0;
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, bandwidth<0>, threads, 0);
  const int blocks = per_sm * p.multiProcessorCount;  // all blocks resident: each pass sweeps the whole array
  printf("resident_blocks %d\n", blocks);
  const long maxw = 384l << 20;  // 1.5 GiB per array
  unsigned *src, *dst;
  cudaMalloc(&src, maxw * 4);
  cudaMalloc(&dst, maxw * 4);
  std::vector<unsigned> host(maxw);
  for (long i = 0; i < maxw; ++i) host[i] = unsigned(i) * 2654435761u + 1;
  cudaMemcpy(src, host.data(), maxw * 4, cudaMemcpyHostToDevice);
  cudaEvent_t a, b;
  cudaEventCreate(&a);
  cudaEventCreate(&b);
  printf("mode words MiB passes ms_median GBps\n");
  for (int mode = 0; mode < 3; ++mode)
    for (long w : {48l << 20, 96l << 20, 192l << 20, 384l << 20}) {
      int passes = int(std::max(1l, (8l << 30) / (w * 4)));  // ~8 GiB per launch
      std::vector<float> t;
      for (int r = 0; r < 7; ++r) {
        cudaEventRecord(a);
        if (mode == 0) bandwidth<0><<<blocks, threads>>>(src, dst, w, passes);
        if (mode == 1) bandwidth<1><<<blocks, threads>>>(src, dst, w, passes);
        if (mode == 2) bandwidth<2><<<blocks, threads>>>(src, dst, w, passes);
        cudaEventRecord(b);
        cudaEventSynchronize(b);
        float ms;
        cudaEventElapsedTime(&ms, a, b);
        if (r >= 2) t.push_back(ms);
      }
      std::sort(t.begin(), t.end());
      double bytes = double(w) * 4 * passes * (mode == 2 ? 2 : 1);
      printf("%s %ld %ld %d %.3f %.0f\n", mode == 0 ? "read" : mode == 1 ? "write" : "copy",
             w, w * 4 >> 20, passes, t[2], bytes / (t[2] * 1e6));
    }
  printf("cuda_status %s\n", cudaGetErrorString(cudaGetLastError()));
}
