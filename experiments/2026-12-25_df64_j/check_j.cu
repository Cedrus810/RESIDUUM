// Compares the unrolled J kernels class by class without Python, like ../2026-12-25_df64_k/check_k.cu:
//   check_base write ref.bin [ATOMS]; check_df64 compare ref.bin [ATOMS]
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cuda_runtime.h>
#include <random>
#include <vector>
#include "gvhf-rys/vhf.cuh"
extern "C" int MD_build_j(double *, double *, int, int, RysIntEnvVars *, int *, int *, int, int, int *, int *, int *, int *,
                          float *, float *, float *, float *, float, int *, int, int *, int, double *);
constexpr int VJ_REG = 11, RT_REG = 31; // VJ_IJ_REGISTERS, RT_TMP_REGISTERS of j_engine.py
// _md_j_engine_quartets_scheme of j_engine.py, for the general kernel
int power2(int n) { int p = 1; while (p * 2 <= n) p *= 2; return p; }
int power2_up(int n) { int p = 1; while (p < n) p *= 2; return p; }
void make_scheme(int *s, int lij, int lkl, bool same, int shm) {
  const int order = lij + lkl, n3ij = (lij + 1) * (lij + 2) * (lij + 3) / 6, n3kl = (lkl + 1) * (lkl + 2) * (lkl + 3) / 6;
  const int rt = (order + 1) * (order + 2) * (order + 3) / 6, unit = order + 1 + rt, threads = 256;
  const int g = std::max(power2_up((n3ij + VJ_REG - 1) / VJ_REG), power2_up((rt + RT_REG - 1) / RT_REG));
  const int counts = shm / (unit * 8);
  int nsq = counts * g >= threads ? threads / g : power2(counts), kl = power2(int(sqrt(double(nsq)))), ij = nsq / kl;
  const bool idx = n3ij * n3kl <= 35 * 56;
  if (idx) shm -= n3ij * n3kl * 2;
  int tilex = 32, tiley = (shm / 8 - nsq * unit - (ij * 4 + ij * n3ij)) / (kl * 4 + kl * n3kl);
  tiley = std::max(4, std::min(tilex, tiley) / 4 * 4);
  if (same) tilex = tiley;
  const int reserve = threads - nsq * unit;
  auto cache = [&] { return std::max(ij * 4 + ij * n3ij, reserve) + kl * tiley * 4 + kl * n3kl * tiley; };
  int size = cache();
  while ((nsq * unit + size) * 8 > shm) { nsq /= 2; kl = power2(int(sqrt(double(nsq)))); ij = nsq / kl; size = cache(); }
  const int v[6] = {ij, kl, threads / nsq, tilex, tiley, (nsq * unit + size) * 8 + (idx ? n3ij * n3kl * 2 : 0)};
  std::copy(v, v + 6, s);
}
template <class T> T *put(const std::vector<T> &v) {
  T *p;
  cudaMalloc(&p, v.size() * sizeof(T));
  cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice);
  return p;
}
int main(int argc, char **argv) {
  const bool write = !strcmp(argv[1], "write");
  const int natm = argc > 3 ? atoi(argv[3]) : 40;
  FILE *f = fopen(argv[2], write ? "wb" : "rb");
  struct Group { int l; double lo, hi; };
  const Group G[] = {{0, .1, 1e4}, {1, .1, 100}, {2, .3, 5}, {3, .5, 3}};
  const int ng = 4, nbas = ng * natm;
  std::mt19937_64 r(5);
  std::uniform_real_distribution<double> u(0, 1);
  std::vector<double> env(20);
  std::vector<int> bas, atm(6 * natm);
  const int xyz = env.size();
  for (int i = 0; i < natm * 3; ++i) env.push_back(16 * u(r) - 8);
  for (auto &g : G)
    for (int a = 0; a < natm; ++a) {
      const int e = env.size(), b[8] = {a, g.l, 1, 1, 0, e, e, xyz + 3 * a};
      env.push_back(g.lo * pow(g.hi / g.lo, u(r)));
      bas.insert(bas.end(), b, b + 8);
    }
  RysIntEnvVars envs{};
  envs.natm = natm; envs.nbas = nbas; envs.atm = put(atm); envs.bas = put(bas); envs.env = put(env);
  // pairs of l = 0 .. 6
  const int P[7][2] = {{0, 0}, {1, 0}, {1, 1}, {2, 1}, {2, 2}, {3, 2}, {3, 3}};
  struct Pairs { int n, size; int *map, *loc; } pair[7];
  int offset = 0;
  for (int p = 0; p < 7; ++p) {
    std::vector<int> map, loc;
    const int start = offset, nf = (p + 1) * (p + 2) * (p + 3) / 6;
    for (int i = 0; i < natm; ++i) for (int j = 0; j < (P[p][0] == P[p][1] ? i + 1 : natm); ++j, offset += nf)
      map.push_back((P[p][0] * natm + i) * nbas + P[p][1] * natm + j), loc.push_back(offset);
    pair[p] = {int(map.size()), offset - start, put(map), put(loc)};
  }
  std::vector<double> dm(offset), vj(offset), ref(offset);
  // density components that fall off with the Gaussians of the pair, as real ones do
  for (int p = 0, q = 0; p < 7; ++p)
    for (int i = 0; i < natm; ++i) for (int j = 0; j < (P[p][0] == P[p][1] ? i + 1 : natm); ++j) {
      const double a = env[bas[(P[p][0] * natm + i) * 8 + 5]], b = env[bas[(P[p][1] * natm + j) * 8 + 5]];
      double d = 0;
      for (int x = 0; x < 3; ++x) d += pow(env[xyz + 3 * i + x] - env[xyz + 3 * j + x], 2);
      for (int l = 0; l <= p; ++l) for (int c = 0; c < (l + 1) * (l + 2) / 2; ++c) q++;
      for (int c = (p + 1) * (p + 2) * (p + 3) / 6; c > 0; --c) dm[q - c] = (2 * u(r) - 1) * exp(-a * b / (a + b) * d) * pow(a * b, .75) / pow(2 * (a + b), p / 2.);
    }
  double *d_dm = put(dm), *d_vj = put(vj);
  float *zero = put(std::vector<float>(natm * natm * 16 + 65536, 0.f));
  int scheme[6], bad = 0;
  cudaDeviceProp prop;
  cudaGetDeviceProperties(&prop, 0);
  for (double omega : {0., .3, -.3}) {
    env[PTR_RANGE_OMEGA] = omega;
    if (!write) printf("omega %.1f: class, max |dJ| / max |J| (ij side, kl side), ms double -> df64\n", omega);
    int c = 0;
    for (int p = 0; p < 7; ++p) for (int q = 0; q <= p; ++q) { // p + q > 5: the general kernel
      const Pairs &a = pair[p], &b = pair[q];
      int s[8] = {P[p][0] * natm, 0, P[p][1] * natm, 0, P[q][0] * natm, 0, P[q][1] * natm, 0};
      make_scheme(scheme, p, q, p == q, int(prop.sharedMemPerBlockOptin) - 1024);
      cudaEvent_t t0, t1;
      cudaEventCreate(&t0); cudaEventCreate(&t1);
      for (int rep = 0; rep < 2; ++rep) { // the first call loads the kernel
        cudaMemset(d_vj, 0, vj.size() * 8);
        cudaEventRecord(t0);
        if (MD_build_j(d_vj, d_dm, 1, offset, &envs, scheme, s, a.n, b.n, a.map, b.map, a.loc, b.loc, zero, zero, zero, zero,
                       -30.f, atm.data(), natm, bas.data(), nbas, env.data())) return 1;
        cudaEventRecord(t1);
      }
      cudaMemcpy(vj.data(), d_vj, vj.size() * 8, cudaMemcpyDeviceToHost);
      float ms, ms0;
      cudaEventElapsedTime(&ms, t0, t1);
      if (write) { fwrite(vj.data(), 8, vj.size(), f), fwrite(&ms, 4, 1, f); continue; }
      if (fread(ref.data(), 8, ref.size(), f) != ref.size() || fread(&ms0, 4, 1, f) != 1) return 2;
      double e[2];
      for (int side = 0; side < 2; ++side) {
        int lo = 0;
        for (int x = 0; x < (side ? q : p); ++x) lo += pair[x].size;
        double d = 0, n = 0;
        for (int x = lo; x < lo + pair[side ? q : p].size; ++x) {
          const double y = fabs(vj[x] - ref[x]);
          d = y == y ? fmax(d, y) : INFINITY;
          n = fmax(n, fabs(ref[x]));
        }
        e[side] = d / n;
      }
      printf("  %d_%d %.0e %.0e %8.2f -> %7.2f (%.2fx)%s", p, q, e[0], e[1], ms0, ms, ms0 / ms, ++c % 3 && p + q < 12 ? "" : "\n");
      bad += !(e[0] < 1e-9 && e[1] < 1e-9);
    }
  }
  fclose(f);
  printf("%s, %d classes over 1e-9, cuda: %s\n", write ? "written" : "compared", bad, cudaGetErrorString(cudaGetLastError()));
}
