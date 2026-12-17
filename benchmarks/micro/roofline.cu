// SM120 microbenchmarks. No timing unless an individual mode is explicitly
// selected.
#include "operands.cuh"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <memory>
#include <type_traits>
#include <vector>
using namespace micro;
enum Mode { FP32 = 10, FP64, DEP, LO, WIDE, HI, MIX32, MIX64, DUAL };
constexpr const char *names[] = {"mma_f16_f32acc",
                                 "mma_f16_f16acc",
                                 "mma_bf16_f32acc",
                                 "mma_tf32",
                                 "mma_fp8",
                                 "mma_e5m2",
                                 "mma_int8",
                                 "mma_int4",
                                 "mma_mxfp8",
                                 "mma_mxfp4",
                                 "fp32_fma",
                                 "fp64_fma",
                                 "fp32_fma_dep",
                                 "imad_lo",
                                 "imad_wide",
                                 "imad_hi",
                                 "concurrency",
                                 "fp64_plus_mma",
                                 "fp64_plus_mma_streams"};
using Word = unsigned long long;
struct Record {
  Word value, cycles;
};
constexpr int threads = 256;
template <int M>
__device__ __forceinline__ Word work(int loops, unsigned u, Word &cycles) {
  if constexpr (M == FP64) {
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
    if constexpr (M == WIDE)
      for (auto &v : a)
        v = 1;
    for (int i = 0; i < loops; ++i) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        if constexpr (M == LO)
          asm volatile("mad.lo.u32 %0,%1,%1,%0;" : "+r"(a[j]) : "r"(u));
        if constexpr (M == WIDE)
          asm volatile("mad.wide.u32 %0,%1,%2,%0;"
                       : "+l"(a[j])
                       : "r"(u), "r"(unsigned(a[j])));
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

struct Stamp {
  Word start, stop;
  unsigned sm, role;
};
template <int M>
__device__ __forceinline__ Word tensor(const Tile *tiles, int warp, int pairs) {
  Fragment f[4];
  Acc d[4] = {};
#pragma unroll
  for (int j = 0; j < 4; ++j)
    f[j] = tiles[(warp * 4 + j) % pool].lanes[threadIdx.x % 32];
  constexpr unsigned scale = M == MX4 ? 0x7f7fu : 127u;
  for (int i = 0; i < pairs; ++i) {
#pragma unroll
    for (int j = 0; j < 4; ++j)
      step<M>(d[j], f[j].a[0], f[j].a[1], f[j].b[0], f[j].b[1], scale, scale);
#pragma unroll
    for (int j = 0; j < 4; ++j)
      step<M>(d[j], f[j].neg[0], f[j].neg[1], f[j].b[0], f[j].b[1], scale,
              scale);
  }
  // One unpaired step makes the signed checksum nontrivial.
  Word total = 0;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    step<M>(d[j], f[j].a[0], f[j].a[1], f[j].b[0], f[j].b[1], scale, scale);
    for (auto v : d[j].x)
      total += v;
  }
  return total;
}
template <int M>
__global__ void kernel(Record *out, Stamp *stamps, const Tile *tiles, int loops,
                       int tcLoops, unsigned u) {
  int id = blockIdx.x * blockDim.x + threadIdx.x, warp = id / 32;
  unsigned sm;
  asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
  unsigned role = M < FP32 || ((M == MIX32 || M == MIX64) && (warp & 1));
  Word cycles = 0, result;
  u += threadIdx.x & 3u;
  Word begin = clock64();
  if constexpr (M < FP32)
    result = tensor<M>(tiles, warp, loops / 2);
  else if constexpr (M == MIX32 || M == MIX64) {
    if (role)
      result = tensor<S8>(tiles, warp, tcLoops / 2);
    else
      result = work<M == MIX32 ? FP32 : FP64>(loops, u, cycles);
  } else
    result = work<M>(loops, u, cycles);
  Word end = clock64();
  if (!(threadIdx.x % 32))
    stamps[warp] = {begin, end, sm, role};
  out[id] = {result, cycles};
}
unsigned scalar(int mode) { return mode >= LO && mode <= HI ? 0x10003u : 3u; }
void launch(int m, int blocks, int loops, int tcLoops, Record *out,
            Stamp *stamps, const Tile *tiles, cudaStream_t s) {
#define RUN(tag)                                                               \
  case tag:                                                                    \
    kernel<tag><<<blocks, threads, 0, s>>>(out, stamps, tiles, loops, tcLoops, \
                                           scalar(m));                         \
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
    RUN(MX8);
    RUN(MX4);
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
Word expected(int m, int loops, unsigned lane) {
  unsigned x = scalar(m) + (lane & 3u);
  if (m == FP64)
    return std::bit_cast<Word>(double(loops * x * x * 8));
  if (m == FP32 || m == DEP) {
    float a = 0;
    for (int i = 0; i < loops; ++i)
      a = std::fma(float(x), float(x), a);
    return std::bit_cast<unsigned>(a * (m == DEP ? 1 : 8));
  }
  Word p = Word(x) * x;
  if (m == WIDE) {
    Word v = 1;
    for (int i = 0; i < loops; ++i)
      v += Word(unsigned(v)) * x;
    return 8 * v;
  }
  return 8ull * unsigned((m == HI ? p >> 32 : p) * loops);
}
// A pass touches the entire array. Volatile loads/stores prevent loop removal.
// Reads use four independent accumulators and one final checksum per thread.
template <int Mode>
__global__ void bandwidth(const unsigned *src, unsigned *dst, int n,
                          int passes) {
  int id = blockIdx.x * blockDim.x + threadIdx.x;
  int stride = blockDim.x * gridDim.x;
  unsigned sums[4] = {};
  for (int j = 0; j < passes; ++j) {
    for (int i = id; i < n; i += 4 * stride) {
#pragma unroll
      for (int l = 0; l < 4; ++l) {
        int pos = i + l * stride;
        if (pos >= n)
          continue;
        unsigned x = pos + unsigned(j);
        if constexpr (Mode != 1)
          asm volatile("ld.global.cg.u32 %0,[%1];"
                       : "=r"(x)
                       : "l"(src + pos)
                       : "memory");
        if constexpr (Mode == 0)
          sums[l] += x;
        else
          asm volatile("st.global.wb.u32 [%0],%1;" ::"l"(dst + pos), "r"(x)
                       : "memory");
      }
    }
  }
  if constexpr (Mode == 0)
    dst[id] = sums[0] + sums[1] + sums[2] + sums[3];
}
constexpr int READ = DUAL + 1, WRITE = READ + 1, COPY = WRITE + 1;
const char *label(int m) {
  static const char *mem[] = {"mem_read", "mem_write", "mem_copy"};
  return m < READ ? names[m] : mem[m - READ];
}
struct Runner {
  int sms, blocks, words;
  Record *out;
  Stamp *stamps;
  Tile *tiles;
  unsigned *src = nullptr, *dst = nullptr;
  cudaStream_t s, t;
  cudaEvent_t start, stop, done;
  std::unique_ptr<Inputs> inputs;
  int current = -1;
  bool randomized = false;
  int tcBlocks, memBlocks;
  Runner(bool check) {
    cudaDeviceProp p{};
    CUDA(cudaGetDeviceProperties(&p, 0));
    if (p.major != 12 || p.minor != 0)
      exit(2);
    sms = check ? 2 : p.multiProcessorCount;
    int active;
    CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, kernel<S8>,
                                                       threads, 0));
    // Keep an entire CTA slot for FP64 and leave room for unequal register use.
    tcBlocks = sms * std::max(1, active - 2);
    blocks = 16 * sms;
    // B1 (2026-12-16): with 16*SMs blocks only ~1/3 of the grid is resident, so
    // each wave re-read its own slice for every pass and the slice fit in L2.
    // Launch only resident blocks so each pass sweeps the whole array, and use
    // an array 16x the L2 size.
    int memActive;
    CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&memActive, bandwidth<2>,
                                                       threads, 0));
    memBlocks = sms * std::max(1, memActive);
    words = check ? 65536 : 384 * 1024 * 1024;
    if (!check && words * 4 <= p.l2CacheSize)
      exit(6);
    CUDA(cudaMalloc(&out, blocks * threads * sizeof(Record)));
    CUDA(cudaMalloc(&stamps, blocks * threads / 32 * sizeof(Stamp)));
    CUDA(cudaMalloc(&tiles, pool * sizeof(Tile)));
    CUDA(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    CUDA(cudaStreamCreateWithFlags(&t, cudaStreamNonBlocking));
    CUDA(cudaEventCreate(&start));
    CUDA(cudaEventCreate(&stop));
    CUDA(cudaEventCreate(&done));
  }
  ~Runner() {
    if (src) {
      CUDA(cudaFree(src));
      CUDA(cudaFree(dst));
    }
    CUDA(cudaFree(tiles));
    CUDA(cudaFree(out));
    CUDA(cudaFree(stamps));
    CUDA(cudaEventDestroy(start));
    CUDA(cudaEventDestroy(stop));
    CUDA(cudaEventDestroy(done));
    CUDA(cudaStreamDestroy(s));
    CUDA(cudaStreamDestroy(t));
  }
  void prepare(int m, bool random) {
    if (current == m && randomized == random)
      return;
    current = m;
    randomized = random;
    if (m >= READ) {
      if (!src) {
        CUDA(cudaMalloc(&src, words * 4));
        CUDA(cudaMalloc(&dst, words * 4));
        std::vector<unsigned> host(words);
        for (unsigned i = 0; i < host.size(); ++i)
          host[i] = i * 2654435761u + 1;
        CUDA(cudaMemcpy(src, host.data(), words * 4, cudaMemcpyHostToDevice));
      }
      CUDA(cudaMemset(dst, 0, words * 4));
      CUDA(cudaDeviceSynchronize());
    } else if (m < FP32 || m >= MIX32) {
      inputs = std::make_unique<Inputs>();
      inputs->fill(m < FP32 ? m : int(S8), random);
      CUDA(cudaMemcpy(tiles, inputs->tile, sizeof(inputs->tile),
                      cudaMemcpyHostToDevice));
    }
  }
  // part=1/2 executes the identical half-grid workload independently.
  void run(int m, bool random, int part, int loops, int tc, int save,
           bool check) {
    prepare(m, random);
    bool mixed = m == MIX32 || m == MIX64;
    int na = m == DUAL ? sms : mixed ? blocks / 2 : m >= READ ? memBlocks : blocks;
    int nb = m == DUAL ? tcBlocks : mixed ? blocks / 2 : 0;
    if (m == DEP && part == 1)
      na = 1;
    int primary = m >= MIX32 ? (m == MIX32 ? FP32 : FP64) : m;
    CUDA(cudaEventRecord(start, s));
    if (m >= READ) {
      if (m == READ)
        bandwidth<0><<<memBlocks, threads, 0, s>>>(src, dst, words, loops);
      if (m == WRITE)
        bandwidth<1><<<memBlocks, threads, 0, s>>>(src, dst, words, loops);
      if (m == COPY)
        bandwidth<2><<<memBlocks, threads, 0, s>>>(src, dst, words, loops);
      CUDA(cudaGetLastError());
    } else if (m == DEP && part == 1) {
      kernel<DEP><<<1, 32, 0, s>>>(out, stamps, tiles, loops, 0, 3);
      CUDA(cudaGetLastError());
    } else if (part == 1)
      launch(primary, na, loops, 0, out, stamps, tiles, s);
    else if (part == 2)
      launch(S8, nb, tc, 0, out, stamps, tiles, s);
    else if (m == DUAL) {
      CUDA(cudaStreamWaitEvent(t, start));
      launch(FP64, na, loops, 0, out, stamps, tiles, s);
      launch(S8, nb, tc, 0, out + na * threads, stamps + na * threads / 32,
             tiles, t);
      CUDA(cudaEventRecord(done, t));
      CUDA(cudaStreamWaitEvent(s, done));
    } else
      launch(m, blocks, loops, tc, out, stamps, tiles, s);
    CUDA(cudaEventRecord(stop, s));
    CUDA(cudaEventSynchronize(stop));
    float ms;
    CUDA(cudaEventElapsedTime(&ms, start, stop));
    int count = (part == 1 ? na : part == 2 ? nb : na + nb) * threads;
    if (m == DEP && part == 1)
      count = 32;
    Word cycles = 0;
    if (check && m >= READ) {
      std::vector<unsigned> data(words);
      CUDA(cudaMemcpy(data.data(), dst, words * 4, cudaMemcpyDeviceToHost));
      for (unsigned i = 0; i < (m == READ ? unsigned(count) : unsigned(words));
           ++i) {
        unsigned v = 0;
        if (m == READ)
          for (unsigned j = i; j < unsigned(words); j += count)
            v += (j * 2654435761u + 1) * loops;
        else
          v = m == WRITE ? i + loops - 1 : i * 2654435761u + 1;
        if (data[i] != v)
          exit(8);
      }
    } else if (check || (m == DEP && part == 1)) {
      std::vector<Record> host(count);
      CUDA(cudaMemcpy(host.data(), out, sizeof(Record) * count,
                      cudaMemcpyDeviceToHost));
      cycles = host[0].cycles;
      for (int i = 0; i < count; ++i) {
        bool secondary =
            part == 2 || (!part && ((mixed && (i / 32) % 2) ||
                                    (m == DUAL && i >= na * threads)));
        int kind = secondary ? int(S8) : primary;
        int warp =
            (m == DUAL && !part && secondary ? (i - na * threads) : i) / 32;
        Word want = kind < FP32 ? inputs->reference(kind, warp, i % 32, random,
                                                    secondary ? tc : loops)
                                : expected(kind, loops, i);
        if (host[i].value != want) {
          fprintf(stderr,
                  "%s random=%d part=%d thread=%d got=%llu expected=%llu\n",
                  label(m), random, part, i, host[i].value, want);
          exit(3);
        }
      }
    }
    if (save && m >= MIX32 && m <= DUAL) {
      std::vector<Stamp> host(count / 32);
      CUDA(cudaMemcpy(host.data(), stamps, host.size() * sizeof(Stamp),
                      cudaMemcpyDeviceToHost));
      FILE *f = fopen("warps.bin", "ab");
      if (!f ||
          fwrite(host.data(), sizeof(Stamp), host.size(), f) != host.size() ||
          fclose(f))
        exit(7);
    }
    if (!check) {
      printf("%.9g %d %d %d %llu\n", ms, na, nb, words, cycles);
      fflush(stdout);
    }
  }
};
static_assert(sizeof(Stamp) == 24);
int main(int argc, char **argv) {
  if (argc != 2)
    return 2;
  bool check = !strcmp(argv[1], "--check");
  if (!check && strcmp(argv[1], "--serve"))
    return 2;
  Runner runner(check);
  if (check) {
    for (int m = 0; m <= COPY; ++m) {
      for (int r = 0; r <= int(m < FP32 || (m >= MIX32 && m <= DUAL)); ++r) {
        for (int part = 0; part <= (m >= MIX32 && m <= DUAL ? 2
                                    : m == DEP              ? 1
                                                            : 0);
             ++part)
          runner.run(m, r, part, 7, 11, 0, true);
        printf("%s %s PASS\n", label(m), r ? "random" : "control");
      }
    }
  } else {
    int m, r, p, a, b, save;
    while (scanf("%d%d%d%d%d%d", &m, &r, &p, &a, &b, &save) == 6) {
      if (m < 0 || m > COPY || p < 0 || p > 2 || a < 1 || b < 1 || !(a & 1) ||
          !(b & 1) ||
          (p && !(m >= MIX32 && m <= DUAL) && !(m == DEP && p == 1)))
        return 2;
      runner.run(m, r, p, a, b, save, false);
    }
  }
}
