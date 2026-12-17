#include "device_caps.h"
#include <algorithm>
#include <cuda_runtime.h>
#include <random>
namespace residuum {
namespace {
struct Tile {
  int8_t a[16][32], b[8][32]; // B stored by column
  int32_t c[16][8];
};
__device__ unsigned pack4(const int8_t *x) {
  unsigned word = 0;
  for (int i = 0; i < 4; ++i)
    word |= unsigned(uint8_t(x[i])) << (8 * i);
  return word;
}
__global__ void mma(Tile *tile) {
  int row = threadIdx.x / 4, k = 4 * (threadIdx.x % 4);
  unsigned a0 = pack4(&tile->a[row][k]), a1 = pack4(&tile->a[row + 8][k]);
  unsigned a2 = pack4(&tile->a[row][k + 16]),
           a3 = pack4(&tile->a[row + 8][k + 16]);
  unsigned b0 = pack4(&tile->b[row][k]), b1 = pack4(&tile->b[row][k + 16]);
  int d[4] = {};
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
  for (int i = 0; i < 4; ++i)
    tile->c[row + 8 * (i / 2)][k / 2 + i % 2] = d[i];
}
#define TRY(call)                                                              \
  do {                                                                         \
    auto status = (call);                                                      \
    if (status != cudaSuccess)                                                 \
      return status;                                                           \
  } while (0)
int check_tiles(Tile *device, ProbeReport &report) {
  std::mt19937 rng(181);
  bool pass = true;
  for (int sample = 0; sample < 3; ++sample) {
    Tile tile{};
    auto next = [&]() {
      return sample == 0 ? 127 : sample == 1 ? -128 : int(rng() % 256) - 128;
    };
    for (auto &row : tile.a)
      for (auto &x : row)
        x = next();
    for (auto &col : tile.b)
      for (auto &x : col)
        x = next();
    auto &result = report.cases[sample];
    for (int i = 0; i < 16; ++i)
      for (int j = 0; j < 8; ++j) {
        int sum = 0;
        for (int h = 0; h < 32; ++h)
          sum += tile.a[i][h] * tile.b[j][h];
        result.expected[i * 8 + j] = sum;
        tile.c[i][j] = INT32_MIN;
      }
    TRY(cudaMemcpy(device, &tile, sizeof(tile), cudaMemcpyHostToDevice));
    mma<<<1, 32>>>(device);
    TRY(cudaGetLastError());
    TRY(cudaMemcpy(&tile, device, sizeof(tile), cudaMemcpyDeviceToHost));
    for (int i = 0; i < 128; ++i) {
      result.actual[i] = tile.c[i / 8][i % 8];
      if (result.actual[i] != result.expected[i])
        pass = false;
    }
  }
  return pass ? 0 : -1;
}
int collect(int device, DeviceCaps &c, ProbeReport &report) {
  cudaDeviceProp p{};
  TRY(cudaGetDeviceProperties(&p, device));
  c.sm_major = p.major;
  c.sm_minor = p.minor;
  c.num_sms = p.multiProcessorCount;
  c.max_threads_per_block = p.maxThreadsPerBlock;
  c.max_regs_per_sm_proxy = p.regsPerMultiprocessor;
  c.smem_per_block_default = p.sharedMemPerBlock;
  c.smem_per_block_optin = p.sharedMemPerBlockOptin;
  c.smem_per_sm = p.sharedMemPerMultiprocessor;
  TRY(cudaMemGetInfo(&c.free_mem, &c.total_mem));
  Tile *tile = nullptr;
  TRY(cudaMalloc(&tile, sizeof(Tile)));
  int result = check_tiles(tile, report);
  auto cleanup = cudaFree(tile);
  if (result)
    return result;
  TRY(cleanup);
  c.mma_s8_m16n8k32 = true;
  return 0;
}
} // namespace
int probe_device(int device, DeviceCaps *out, ProbeReport *report) {
  if (!out || !report)
    return cudaErrorInvalidValue;
  *out = {};
  *report = {};
  int saved;
  TRY(cudaGetDevice(&saved));
  TRY(cudaSetDevice(device));
  int result = collect(device, *out, *report);
  auto restore = cudaSetDevice(saved);
  return result ? result : int(restore);
}
int query_device_caps(int device, DeviceCaps *out) {
  ProbeReport report{};
  return probe_device(device, out, &report);
}
#undef TRY
} // namespace residuum
