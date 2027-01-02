// D0a: how much INT8 MMA work fits next to saturated FP32 FMAs.
// A body is 320 FFMAs per thread on independent chains with D MMAs spread evenly over it.
// One MMA of a warp costs its sub-partition as much time as 16 FFMAs (C0: 957.5 TOPS against
// 120.8 TFLOP/s), so D MMAs per 320*period FFMAs is a time ratio of D/(20*period).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <map>
#include <numeric>
#include <random>
#include <string>
#include <vector>
#define CUDA(call)                                                             \
  do {                                                                         \
    auto err = (call);                                                         \
    if (err != cudaSuccess) {                                                  \
      fprintf(stderr, "%d %s: %s\n", __LINE__, #call, cudaGetErrorString(err)); \
      exit(2);                                                                 \
    }                                                                          \
  } while (0)

#ifdef SMOKE_SM75 // Turing has only the smaller INT8 shape. For correctness runs.
constexpr int M = 8, K = 16;
#else
constexpr int M = 16, K = 32;
#endif
constexpr int WORDS = K / 16, FRAGMENTS = 128, BODY = 320, DENSE = 20;
constexpr int threads = 256, warps = threads / 32;

// NONE: FP32 only. SAME: MMAs inside every warp, behind a predicate. Switched off, the same machine
// code is the baseline: between two compiled variants the register allocation alone moved the FP32
// rate by 20 %. ODD: odd warps do MMAs, the split of C0. FOUR: warps 4-7 of
// eight do them, so that every sub-partition gets both kinds if warps map to it modulo 4.
// PURE: MMAs only.
enum Role { NONE, SAME, ODD, FOUR, PURE };
const char *roles[] = {"none", "same", "odd", "four", "pure"};

struct Lane {
  unsigned a[WORDS], b[WORDS];
};
struct Fragment {
  Lane lane[32];
};
struct Inputs {
  Fragment f[FRAGMENTS];
  float x[4][4], y[4][4];
};
struct Out {
  unsigned fp, mma;
};
struct Stamp {
  unsigned long long start, stop;
  unsigned sm, role;
};

__device__ __forceinline__ void mma(unsigned (&d)[4], const Lane &f, int on) {
#ifdef SMOKE_SM75
  asm volatile("{ .reg .pred p; setp.ne.s32 p,%4,0;"
               "@p mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
               "{%0,%1},{%2},{%3},{%0,%1}; }"
               : "+r"(d[0]), "+r"(d[1])
               : "r"(f.a[0]), "r"(f.b[0]), "r"(on));
#else
  asm volatile("{ .reg .pred p; setp.ne.s32 p,%8,0;"
               "@p mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
               "{%0,%1,%2,%3},{%4,%4,%5,%5},{%6,%7},{%0,%1,%2,%3}; }"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
               : "r"(f.a[0]), "r"(f.a[1]), "r"(f.b[0]), "r"(f.b[1]), "r"(on));
#endif
}

// ptxas moves sparse MMAs together. There one word of A is the chain that was just written: the
// MMA can then neither move up nor past the next step of that chain, at no extra instruction.
__host__ __device__ constexpr bool anchored(int d) { return d == 2 || d == 4; }

// Every step contracts the chain, so its value stays bounded and keeps toggling.
template <int SRC, int C, int D, int MC>
__device__ __forceinline__ void body(float (&v)[C], const float (&x)[4],
                                     const float (&y)[4], unsigned (&d)[MC][4],
                                     const Lane (&f)[MC], int on) {
#pragma unroll
  for (int k = 0; k < BODY; ++k) {
    if constexpr (D > 0)
      if (k % (BODY / D) == 0) {
        Lane g = f[(k / (BODY / D)) % MC];
        if constexpr (anchored(D))
          g.a[WORDS - 1] = __float_as_uint(v[(k + C - 1) % C]);
        mma(d[(k / (BODY / D)) % MC], g, on);
      }
    int i = (k + k / C) & 3;
    if constexpr (SRC == 2)
      asm volatile("fma.rn.f32 %0,%0,%1,%1;" : "+f"(v[k % C]) : "f"(x[i]));
    else
      asm volatile("fma.rn.f32 %0,%0,%1,%2;"
                   : "+f"(v[k % C])
                   : "f"(x[i]), "f"(y[i]));
  }
}

// part 1 runs only the FP32 warps of a split, part 2 only the MMA warps.
template <int SRC, int C, int D, int R>
__global__ void kernel(const Inputs *in, Out *out, Stamp *stamps, int loops,
                       int period, int tc, int part, int on) {
  constexpr bool split = R == ODD || R == FOUR;
  constexpr int MC = split || R == PURE ? 4 : 2;
  const int id = blockIdx.x * threads + threadIdx.x, warp = id / 32,
            lane = threadIdx.x & 31;
  const unsigned role = R == PURE  ? 1
                        : R == ODD ? warp & 1
                        : R == FOUR ? (warp >> 2) & 1
                                    : 0;
  unsigned sm;
  asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
  unsigned d[MC][4] = {};
  Lane f[MC] = {};
  if constexpr (R != NONE)
#pragma unroll
    for (int j = 0; j < MC; ++j)
      f[j] = in->f[(warp * MC + j) % FRAGMENTS].lane[lane];
  float v[C] = {}, x[4], y[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    x[j] = in->x[lane & 3][j];
    y[j] = in->y[lane & 3][j];
  }
  const bool off = split && part && part != int(role) + 1;
  const unsigned long long start = clock64();
  if (!off) {
    if ((split || R == PURE) && role) {
#pragma unroll 1
      for (int i = 0; i < tc; ++i)
#pragma unroll
        for (int j = 0; j < DENSE; ++j)
          mma(d[j % MC], f[j % MC], 1);
    } else if constexpr (R != PURE) {
#pragma unroll 1
      for (int i = 0; i < loops; ++i) {
        body<SRC, C, R == SAME ? D : 0>(v, x, y, d, f, on);
#pragma unroll 1
        for (int j = 1; j < period; ++j)
          body<SRC, C, 0>(v, x, y, d, f, on);
      }
    }
  }
  const unsigned long long stop = clock64();
  if (!lane)
    stamps[warp] = {start, stop, sm, role};
  Out o = {};
#pragma unroll
  for (int j = 0; j < C; ++j)
    o.fp = o.fp * 31 + __float_as_uint(v[j]);
#pragma unroll
  for (int j = 0; j < MC; ++j)
#pragma unroll
    for (int l = 0; l < 4; ++l)
      o.mma += d[j][l];
  out[id] = o;
}

using Fn = void (*)(const Inputs *, Out *, Stamp *, int, int, int, int, int);
struct Variant {
  std::string stage;
  Fn fn;
  int src, chains, d, role, period, blocks, part, on;
  int loops = 65, tc = 65;
  int regs = 0;
};
template <int SRC, int C, int D, int R>
Variant make(const char *stage, int period, int blocks, int part = 0,
             int on = 1) {
  return {stage, kernel<SRC, C, D, R>, SRC, C, D, R, period, blocks, part, on};
}

template <int SRC> void sweep(std::vector<Variant> &v, int b) {
  v.push_back(make<SRC, 4, 0, NONE>("sweep", 1, b));
  v.push_back(make<SRC, 8, 0, NONE>("sweep", 1, b));
  v.push_back(make<SRC, 16, 0, NONE>("sweep", 1, b));
  v.push_back(make<SRC, 20, 0, NONE>("sweep", 1, b));
}
template <int SRC> void mixes(std::vector<Variant> &v, int b) {
  v.push_back(make<SRC, 16, 0, NONE>("mix", 1, b));
  for (int on : {1, 0}) {
    v.push_back(make<SRC, 16, 1, SAME>("mix", 5, b, 0, on));  // 1 %
    v.push_back(make<SRC, 16, 1, SAME>("mix", 2, b, 0, on));  // 2.5 %
    v.push_back(make<SRC, 16, 1, SAME>("mix", 1, b, 0, on));  // 5 %
    v.push_back(make<SRC, 16, 2, SAME>("mix", 1, b, 0, on));  // 10 %
    v.push_back(make<SRC, 16, 4, SAME>("mix", 1, b, 0, on));  // 20 %
    v.push_back(make<SRC, 16, 20, SAME>("mix", 1, b, 0, on)); // 100 %
  }
  for (int part : {1, 2, 0}) {
    v.push_back(make<SRC, 16, 0, ODD>("split", 1, b, part));
    v.push_back(make<SRC, 16, 0, FOUR>("split", 1, b, part));
  }
}

struct Bench {
  int sms, limit;
  Inputs host;
  int values[FRAGMENTS][2][8][K];
  Inputs *in;
  Out *out;
  Stamp *stamps;
  cudaEvent_t start, stop;
  Bench(bool check) {
    cudaDeviceProp p{};
    CUDA(cudaGetDeviceProperties(&p, 0));
    sms = check ? 2 : p.multiProcessorCount;
    limit = sms * p.maxThreadsPerMultiProcessor;
    memset(&host, 0, sizeof host);
    std::mt19937 gen(181);
    // Same data along all rows of A; layout of the PTX fragments for row.col.
    for (int t = 0; t < FRAGMENTS; ++t)
      for (int s = 0; s < 2; ++s)
        for (int r = 0; r < 8; ++r)
          for (int k = 0; k < K; ++k) {
            int z = int(gen() % 255) - 127;
            values[t][s][r][k] = z;
            Lane &l = host.f[t].lane[r * 4 + k / 4 % 4];
            (s ? l.b : l.a)[k / 16] |= unsigned(z & 255) << (8 * (k % 4));
          }
    for (int l = 0; l < 4; ++l)
      for (int j = 0; j < 4; ++j) {
        host.x[l][j] = (j & 1 ? -1.f : 1.f) * (.5f + gen() * 1e-10f);
        host.y[l][j] = (j & 2 ? -1.f : 1.f) * (.5f + gen() * 1e-10f);
      }
    CUDA(cudaMalloc(&in, sizeof host));
    CUDA(cudaMemcpy(in, &host, sizeof host, cudaMemcpyHostToDevice));
    CUDA(cudaMalloc(&out, limit * sizeof(Out)));
    CUDA(cudaMalloc(&stamps, limit / 32 * sizeof(Stamp)));
    CUDA(cudaEventCreate(&start));
    CUDA(cudaEventCreate(&stop));
  }
  double run(const Variant &v) {
    CUDA(cudaEventRecord(start));
    v.fn<<<sms * v.blocks, threads>>>(in, out, stamps, v.loops, v.period, v.tc,
                                      v.part, v.on);
    CUDA(cudaGetLastError());
    CUDA(cudaEventRecord(stop));
    CUDA(cudaEventSynchronize(stop));
    float ms;
    CUDA(cudaEventElapsedTime(&ms, start, stop));
    return ms;
  }
  static bool split(const Variant &v) { return v.role == ODD || v.role == FOUR; }
  // Warp-level instruction counts of one launch.
  std::pair<double, double> work(const Variant &v) const {
    double w = double(sms) * v.blocks * warps;
    if (v.role == PURE)
      return {0, w * v.tc * DENSE};
    if (split(v))
      return {v.part == 2 ? 0 : w / 2 * v.loops * v.period * BODY,
              v.part == 1 ? 0 : w / 2 * v.tc * DENSE};
    return {w * v.loops * v.period * BODY,
            v.role == SAME && v.on ? w * v.loops * v.d : 0};
  }
  // Bytes of the chains that anchored MMAs read, summed over the run.
  struct Anchors {
    unsigned sum[2][4][4];
  };
  unsigned fp(const Variant &v, int lane, Anchors &sums) const {
    const float *x = host.x[lane & 3], *y = host.y[lane & 3];
    std::vector<float> c(v.chains);
    for (int i = 0; i < v.loops * v.period; ++i)
      for (int k = 0; k < BODY; ++k) {
        if (v.role == SAME && anchored(v.d) && k % (BODY / v.d) == 0) {
          signed char byte[4];
          memcpy(byte, &c[(k + v.chains - 1) % v.chains], 4);
          for (int l = 0; l < 4; ++l)
            sums.sum[k / (BODY / v.d) % 2][lane][l] += unsigned(int(byte[l]));
        }
        int j = (k + k / v.chains) & 3;
        float &a = c[k % v.chains];
        a = std::fma(a, x[j], v.src == 2 ? x[j] : y[j]);
      }
    unsigned h = 0;
    for (float a : c) {
      unsigned u;
      memcpy(&u, &a, 4);
      h = h * 31 + u;
    }
    return h;
  }
  unsigned tensor(const Variant &v, int warp, int lane, bool alone,
                  const Anchors &sums) const {
    const int mc = alone ? 4 : 2, per = alone ? DENSE : v.d;
    unsigned total = 0;
    for (int j = 0; j < mc; ++j) {
      unsigned n = 0;
      for (int i = 0; i < per; ++i)
        n += i % mc == j;
      n *= alone ? v.tc : v.loops;
      for (int col = 0; col < 2; ++col) {
        const auto &t = values[(warp * mc + j) % FRAGMENTS];
        for (int k = 0; k < K; ++k) {
          unsigned a = n * unsigned(t[0][lane / 4][k]);
          if (v.role == SAME && anchored(v.d) && k >= K - 16)
            a = sums.sum[j][k / 4 % 4][k % 4];
          total += a * unsigned(t[1][lane % 4 * 2 + col][k]) * (M / 8);
        }
      }
    }
    return total;
  }
  bool verify(const Variant &v) {
    int n = sms * v.blocks * threads;
    std::vector<Out> got(n);
    CUDA(cudaMemcpy(got.data(), out, n * sizeof(Out), cudaMemcpyDeviceToHost));
    unsigned want[4], zero = 0;
    Anchors sums = {};
    for (int l = 0; l < 4; ++l)
      want[l] = v.role == PURE ? zero : fp(v, l, sums);
    for (int i = 0; i < n; ++i) {
      int warp = i / 32, lane = i % 32;
      int role = v.role == PURE   ? 1
                 : v.role == ODD  ? warp & 1
                 : v.role == FOUR ? (warp >> 2) & 1
                                  : 0;
      bool off = split(v) && v.part && v.part != role + 1;
      Out e = {off || role ? zero : want[lane & 3],
               off || !v.on || v.role == NONE || (split(v) && !role)
                   ? zero
                   : tensor(v, warp, lane, role, sums)};
      if (got[i].fp != e.fp || got[i].mma != e.mma) {
        fprintf(stderr, "%s thread %d: %08x %08x, expected %08x %08x\n",
                roles[v.role], i, got[i].fp, got[i].mma, e.fp, e.mma);
        return false;
      }
    }
    return true;
  }
  // Blocks on the busiest SM, the median cycles of each kind of warp, and in cycles[2] the median over
  // the SMs of the time from the first start to the last stop, all on the clock of that SM.
  void spans(const Variant &v, int &busiest, double (&cycles)[3]) {
    int n = sms * v.blocks * warps;
    std::vector<Stamp> s(n);
    CUDA(cudaMemcpy(s.data(), stamps, n * sizeof(Stamp),
                    cudaMemcpyDeviceToHost));
    std::map<unsigned, int> count;
    std::map<unsigned, std::pair<unsigned long long, unsigned long long>> span;
    std::vector<double> t[2];
    for (auto &w : s) {
      if (!count[w.sm]++)
        span[w.sm] = {w.start, w.stop};
      auto &e = span[w.sm];
      e = {std::min(e.first, w.start), std::max(e.second, w.stop)};
      t[w.role].push_back(double(w.stop - w.start));
    }
    std::vector<double> all;
    for (auto &e : span)
      all.push_back(double(e.second.second - e.second.first));
    std::nth_element(all.begin(), all.begin() + all.size() / 2, all.end());
    cycles[2] = all[all.size() / 2];
    busiest = 0;
    for (auto &c : count)
      busiest = std::max(busiest, c.second / warps);
    for (int r = 0; r < 2; ++r) {
      cycles[r] = 0;
      if (t[r].size()) {
        std::nth_element(t[r].begin(), t[r].begin() + t[r].size() / 2,
                         t[r].end());
        cycles[r] = t[r][t[r].size() / 2];
      }
    }
  }
};

double now() {
  return std::chrono::duration<double>(
             std::chrono::system_clock::now().time_since_epoch())
      .count();
}

int main(int argc, char **argv) {
  const bool check = argc == 2 && !strcmp(argv[1], "--check");
  const bool quick = argc == 2 && !strcmp(argv[1], "--quick"); // plumbing only
  const bool mix = argc == 2 && !strcmp(argv[1], "--mix"); // only the MMAs inside FP32 warps
  // One variant at a time without a pause, so that each settles at its own clock. The clock follows the
  // power with a delay, which a rotation of 50 ms launches charges to the next variant.
  const bool steady = argc == 2 && !strcmp(argv[1], "--steady");
  if (!check && !quick && !mix && !steady && !(argc == 2 && !strcmp(argv[1], "--measure")))
    return 2;
  Bench bench(check);
  std::vector<Variant> all;
  for (int b : check ? std::vector<int>{1} : std::vector<int>{1, 2, 4, 8}) {
    sweep<2>(all, b);
    sweep<3>(all, b);
  }
  for (int b : check ? std::vector<int>{1} : std::vector<int>{2, 4}) {
    mixes<2>(all, b);
    mixes<3>(all, b);
    all.push_back(make<2, 16, 0, PURE>("mix", 1, b));
  }
  std::vector<Variant> fit;
  for (auto &v : all) {
    if ((mix || steady) && v.stage != "mix")
      continue;
    if (steady && (v.blocks != 4 || (v.src != 3 && v.role != PURE)))
      continue;
    int active;
    CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, v.fn, threads, 0));
    cudaFuncAttributes a;
    CUDA(cudaFuncGetAttributes(&a, v.fn));
    v.regs = a.numRegs;
    if (a.localSizeBytes)
      fprintf(stderr, "spill: %s src%d chains%d %zu bytes\n", roles[v.role],
              v.src, v.chains, a.localSizeBytes);
    // Everything must be resident at once, or the rate would include a second wave.
    if (v.blocks <= active)
      fit.push_back(v);
    else
      fprintf(stderr, "skip: %s src%d chains%d blocks%d, only %d resident\n",
              roles[v.role], v.src, v.chains, v.blocks, active);
  }
  if (check) {
    int bad = 0;
    for (auto &v : fit) {
      v.loops = 7;
      v.tc = 5;
      bench.run(v);
      bool ok = bench.verify(v);
      bad += !ok;
      printf("%s src%d chains%d d%d period%d %s part%d on%d regs%d %s\n",
             v.stage.c_str(), v.src, v.chains, v.d, v.period, roles[v.role],
             v.part, v.on, v.regs, ok ? "PASS" : "FAIL");
    }
    printf("%zu variants, %d failed\n", fit.size(), bad);
    return bad ? 3 : 0;
  }
  // About 50 ms per launch. Both halves of a split are calibrated alone to the same time.
  const double target = quick ? 2 : 50;
  for (int pass = 0; pass < 3; ++pass)
    for (auto &v : fit) {
      if (Bench::split(v) && !v.part)
        continue;
      int &n = v.role == PURE || v.part == 2 ? v.tc : v.loops;
      double ms = bench.run(v);
      n = std::max(1, int(std::lround(n * std::min(64., target / ms))));
    }
  for (auto &v : fit)
    if (Bench::split(v) && !v.part)
      for (auto &w : fit)
        if (w.fn == v.fn && w.blocks == v.blocks) {
          if (w.part == 1)
            v.loops = w.loops;
          if (w.part == 2)
            v.tc = w.tc;
        }
  puts("time,stage,round,src,chains,role,d,period,blocks,part,on,regs,ffma,mma,ms,"
       "busiest,fp_cycles,mma_cycles,sm_cycles");
  for (double t = now(); now() - t < (quick ? 0 : steady ? 5 : 10);) // warm up on the real mixture
    for (auto &v : fit)
      bench.run(v);
  std::mt19937 gen(1);
  std::vector<size_t> order(fit.size());
  std::iota(order.begin(), order.end(), 0);
  const int rounds = quick ? 2 : 20, settle = 25; // about 1.25 s before the samples of a steady run
  for (int i = 0; i < rounds * int(fit.size()); ++i) {
      const int round = steady ? i % rounds : i / int(fit.size());
      if (!steady && i % fit.size() == 0)
        std::shuffle(order.begin(), order.end(), gen);
      const Variant &v = fit[steady ? i / rounds : order[i % fit.size()]];
      if (steady && round == 0)
        for (int j = 0; j < settle; ++j)
          bench.run(v);
      if (v.stage == "sweep" && round >= 8)
        continue;
      double ms = bench.run(v);
      auto [ffma, mmas] = bench.work(v);
      int busiest;
      double cycles[3];
      bench.spans(v, busiest, cycles);
      printf("%.3f,%s,%d,%d,%d,%s,%d,%d,%d,%d,%d,%d,%.0f,%.0f,%.6f,%d,%.0f,%.0f,%.0f\n",
             now(), v.stage.c_str(), round, v.src, v.chains, roles[v.role], v.d,
             v.period, v.blocks, v.part, v.on, v.regs, ffma, mmas, ms, busiest,
             cycles[0], cycles[1], cycles[2]);
    }
}
