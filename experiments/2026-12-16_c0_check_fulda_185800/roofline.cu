// SM120 microbenchmarks. No timing unless an individual mode is explicitly
// selected.
#include "atoms.cuh"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <type_traits>
#include <vector>
using namespace micro;
enum Mode { FP32 = 8, FP64, DEP, LO, WIDE, HI, MIX32, MIX64, DUAL };
constexpr const char *names[] = {"mma_f16_f32acc",
                                 "mma_f16_f16acc",
                                 "mma_bf16_f32acc",
                                 "mma_tf32",
                                 "mma_fp8",
                                 "mma_e5m2",
                                 "mma_int8",
                                 "mma_int4",
                                 "fp32_fma",
                                 "fp64_fma",
                                 "fp32_fma_dep",
                                 "imad_lo",
                                 "imad_wide",
                                 "imad_hi",
                                 "concurrency",
                                 "fp64_plus_mma",
                                 "fp64_plus_mma_streams"};
constexpr int depth[] = {16, 16, 16, 8, 32, 32, 32, 64};
constexpr unsigned ones[] = {0x3c003c00, 0x3c003c00, 0x3f803f80, 0x3f800000,
                             0x38383838, 0x3c3c3c3c, 0x01010101, 0x11111111};
using Word = unsigned long long;
struct Record {
  Word value, cycles;
};
constexpr int threads = 256;
template <int M>
__device__ __forceinline__ Word work(int loops, unsigned u, Word &cycles) {
  if constexpr (M < FP32) {
    Acc d[4] = {};
    for (int i = 0; i < loops; ++i) {
#pragma unroll
      for (int j = 0; j < 4; ++j)
        step<M>(d[j], u, u, u, u);
    }
    Word total = 0;
    for (auto &a : d)
      for (auto v : a.x)
        total += v;
    return total;
  } else if constexpr (M == FP64) {
    double a[8] = {};
    double x = double(u);
    for (int i = 0; i < loops; ++i) {
#pragma unroll
      for (int j = 0; j < 8; ++j)
        asm volatile("fma.rn.f64 %0,%1,%1,%0;" : "+d"(a[j]) : "d"(x));
    }
    double sum = 0;
    for (auto v : a)
      sum += v;
    return __double_as_longlong(sum);
  } else if constexpr (M == FP32 || M == DEP) {
    constexpr int count = M == DEP ? 1 : 8;
    float a[count] = {};
    float x = float(u);
    Word begin = clock64();
    for (int i = 0; i < loops; ++i) {
#pragma unroll
      for (int j = 0; j < count; ++j)
        asm volatile("fma.rn.f32 %0,%1,%1,%0;" : "+f"(a[j]) : "f"(x));
    }
    cycles = clock64() - begin;
    float sum = 0;
    for (auto v : a)
      sum += v;
    return __float_as_uint(sum);
  } else {
    using U = std::conditional_t<M == WIDE, Word, unsigned>;
    U a[8] = {};
    for (int i = 0; i < loops; ++i) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        if constexpr (M == LO)
          asm volatile("mad.lo.u32 %0,%1,%1,%0;" : "+r"(a[j]) : "r"(u));
        if constexpr (M == WIDE)
          asm volatile("mad.wide.u32 %0,%1,%1,%0;" : "+l"(a[j]) : "r"(u));
        if constexpr (M == HI)
          asm volatile("mad.hi.u32 %0,%1,%1,%0;" : "+r"(a[j]) : "r"(u));
      }
    }
    Word sum = 0;
    for (auto v : a)
      sum += v;
    return sum;
  }
}
template <int M>
__global__ void kernel(Record *out, int loops, unsigned u, unsigned scalar) {
  int id = blockIdx.x * blockDim.x + threadIdx.x;
  Word cycles = 0, result;
  if constexpr (M == MIX32 || M == MIX64) {
    if ((threadIdx.x / 32) % 2)
      result = work<S8>(loops, u, cycles);
    else
      result = work<M == MIX32 ? FP32 : FP64>(loops, scalar, cycles);
  } else
    result = work<M>(loops, u, cycles);
  out[id] = {result, cycles};
}
unsigned scalar(int mode) { return mode >= LO && mode <= HI ? 0x10003u : 3u; }
void launch(int m, int blocks, int loops, Record *out, cudaStream_t s) {
  unsigned u = m < FP32 ? ones[m] : m >= MIX32 ? ones[S8] : scalar(m);
#define RUN(tag)                                                               \
  case tag:                                                                    \
    kernel<tag><<<blocks, threads, 0, s>>>(out, loops, u, scalar(m));          \
    break
  switch (m) {
    RUN(F16);
    RUN(HalfAcc);
    RUN(BF16);
    RUN(TF32);
    RUN(E4);
    RUN(E5);
    RUN(S8);
    RUN(S4);
    RUN(FP32);
    RUN(FP64);
    RUN(DEP);
    RUN(LO);
    RUN(WIDE);
    RUN(HI);
    RUN(MIX32);
    RUN(MIX64);
  default:
    abort();
  }
#undef RUN
  CUDA(cudaGetLastError());
}
Word expected(int m, int loops) {
  if (m < FP32) {
    unsigned v = loops * depth[m];
    if (m == HalfAcc) {
      // Positive integer up to 2048, exactly representable.
      unsigned bits = std::bit_cast<unsigned>(float(v));
      unsigned h = (bits - 0x38000000u) >> 13;
      return 8ull * (h * 65537u);
    }
    if (m <= E5)
      v = std::bit_cast<unsigned>(float(v));
    return 16ull * v;
  }
  if (m == FP64)
    return std::bit_cast<Word>(double(loops * 9 * 8));
  if (m == FP32 || m == DEP) {
    float a = 0;
    for (int i = 0; i < loops; ++i)
      a = std::fma(3.f, 3.f, a);
    return std::bit_cast<unsigned>(a * (m == DEP ? 1 : 8));
  }
  Word p = Word(scalar(m)) * scalar(m);
  if (m == WIDE)
    return p * loops * 8;
  return 8ull * unsigned((m == HI ? p >> 32 : p) * loops);
}
int main(int argc, char **argv) {
  if (argc < 2)
    return 2;
  bool check = !strcmp(argv[1], "--check");
  int device;
  cudaDeviceProp p{};
  CUDA(cudaGetDevice(&device));
  CUDA(cudaGetDeviceProperties(&p, device));
  if (p.major != 12 || p.minor != 0)
    return 2;
  int blocks = check ? 2 : 16 * p.multiProcessorCount;
  size_t count = blocks * threads;
  Record *out;
  CUDA(cudaMalloc(&out, 2 * count * sizeof(Record)));
  cudaStream_t s, t;
  CUDA(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
  CUDA(cudaStreamCreateWithFlags(&t, cudaStreamNonBlocking));
  cudaEvent_t start, stop, done;
  CUDA(cudaEventCreate(&start));
  CUDA(cudaEventCreate(&stop));
  CUDA(cudaEventCreate(&done));
  bool found = false;
  for (int m = 0; m <= DUAL; ++m) {
    if (!check && strcmp(argv[1], names[m]))
      continue;
    found = true;
    int loops = m == HalfAcc ? 128 : 512;
    int rounds = check ? 1 : 25;
    bool dual = m == DUAL;
    // One isolated warp, clock delta includes the branch and loop overhead.
    if (m == DEP) {
      for (int i = 0; i < (check ? 1 : 25); ++i) {
        kernel<DEP><<<1, 32, 0, s>>>(out, 4096, 3, 3);
        CUDA(cudaGetLastError());
        Record r;
        CUDA(cudaStreamSynchronize(s));
        CUDA(cudaMemcpy(&r, out, sizeof(r), cudaMemcpyDeviceToHost));
        if (r.value != expected(DEP, 4096) || !r.cycles)
          return 4;
        if (!check && i >= 5)
          printf("dep_cycles,1,4096,0,%.12g,0\n", r.cycles / 4096.);
      }
    }
    for (int rep = 0; rep < rounds; ++rep) {
      CUDA(cudaEventRecord(start, s));
      if (dual) {
        CUDA(cudaStreamWaitEvent(t, start));
        launch(S8, blocks, loops, out + count, t);
        CUDA(cudaEventRecord(done, t));
      }
      launch(dual ? FP64 : m, blocks, loops, out, s);
      if (dual)
        CUDA(cudaStreamWaitEvent(s, done));
      CUDA(cudaEventRecord(stop, s));
      CUDA(cudaEventSynchronize(stop));
      if (check || rep == rounds - 1) {
        std::vector<Record> host(count * (1 + dual));
        CUDA(cudaMemcpy(host.data(), out, host.size() * sizeof(Record),
                        cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < host.size(); ++i) {
          int kind = dual ? (i < count ? FP64 : S8)
                     : m >= MIX32
                         ? ((i / 32) % 2 ? int(S8) : (m == MIX32 ? FP32 : FP64))
                         : m;
          if (host[i].value != expected(kind, loops)) {
            fprintf(stderr, "%s thread %zu got %llu expected %llu\n", names[m],
                    i, host[i].value, expected(kind, loops));
            return 3;
          }
        }
        if (check)
          printf("%s PASS %zu\n", names[m], host.size());
      }
      if (!check && rep >= 5) {
        float ms;
        CUDA(cudaEventElapsedTime(&ms, start, stop));
        double units = count * double(loops) / (ms * 1e9);
        double rate =
            m < FP32 ? units * 32 * depth[m] : units * (m == DEP ? 2 : 16);
        double other = 0;
        if (m >= MIX32) {
          if (!dual)
            rate *= 0.5;
          other = units * 32 * depth[S8] * (dual ? 1 : 0.5);
        }
        printf("%s,%d,%d,%g,%.12g,%.12g\n", names[m], blocks, loops, ms, rate,
               other);
      }
    }
  }
  CUDA(cudaFree(out));
  CUDA(cudaEventDestroy(start));
  CUDA(cudaEventDestroy(stop));
  CUDA(cudaEventDestroy(done));
  CUDA(cudaStreamDestroy(s));
  CUDA(cudaStreamDestroy(t));
  return found ? 0 : 2;
}
