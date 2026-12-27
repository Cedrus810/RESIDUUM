// Compares the gradient kernels class by class without Python, like ../2026-12-25_df64_k/check_k.cu:
//   check_base write ref.bin [ATOMS]; check_df64 compare ref.bin [ATOMS]
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cuda_runtime.h>
#include <map>
#include <random>
#include <string>
#include <vector>
#include "gvhf-rys/vhf.cuh"
extern "C" int RYS_per_atom_jk_ip1(double *, double, double, double *, int, int, RysIntEnvVars, int *, int *, int, int, uint32_t *,
                                   uint32_t *, float *, float *, float *, float *, float *, float *, float, float, uint32_t *,
                                   double *, int *, int, int *, int, double *);
template <class T> T *put(const std::vector<T> &v) {
  T *p;
  cudaMalloc(&p, v.size() * sizeof(T));
  cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice);
  return p;
}
int main(int argc, char **argv) {
  const bool write = !strcmp(argv[1], "write");
  const int natm = argc > 3 ? atoi(argv[3]) : 12;
  FILE *f = fopen(argv[2], write ? "wb" : "rb");
  struct Group { int l, np; double lo, hi; };
  const Group G[] = {{0, 1, .1, 5}, {0, 3, 1, 1e4}, {1, 1, .1, 5}, {1, 2, 1, 100}, {2, 1, .3, 5}, {3, 1, .5, 3}};
  const int ng = 6, nbas = ng * natm;
  std::mt19937_64 r(5);
  std::uniform_real_distribution<double> u(0, 1);
  std::vector<double> env(20);
  std::vector<int> bas, atm, loc{0};
  const int xyz = env.size();
  for (int i = 0; i < natm * 3; ++i) env.push_back(12 * u(r) - 6);
  for (int g = 0; g < ng; ++g)
    for (int a = 0; a < natm; ++a) {
      const int e = env.size();
      for (int p = 0; p < G[g].np; ++p) env.push_back(G[g].lo * pow(G[g].hi / G[g].lo, u(r)));
      for (int p = 0; p < G[g].np; ++p) env.push_back(pow(2 * env[e + p] / M_PI, .75) * pow(4 * env[e + p], G[g].l / 2.) / G[g].np);
      const int b[8] = {a, G[g].l, G[g].np, 1, 0, e, e + G[g].np, xyz + 3 * a};
      bas.insert(bas.end(), b, b + 8);
      loc.push_back(loc.back() + (G[g].l + 1) * (G[g].l + 2) / 2);
    }
  atm.resize(6 * natm);
  const int nao = loc.back();
  std::vector<double> dm(size_t(2) * nao * nao), vk(natm * 3), ref(natm * 3);
  for (int m = 0; m < 2; ++m) for (int i = 0; i < nao; ++i) for (int j = 0; j <= i; ++j)
    dm[(size_t(m) * nao + i) * nao + j] = dm[(size_t(m) * nao + j) * nao + i] = 2 * u(r) - 1;
  RysIntEnvVars envs{};
  envs.natm = natm; envs.nbas = nbas; envs.atm = put(atm); envs.bas = put(bas); envs.env = put(env); envs.ao_loc = put(loc);
  double *d_dm = put(dm), *d_vk = put(vk);
  float *zero = put(std::vector<float>(nbas * nbas, 0.f)), *diffuse = put(std::vector<float>(nbas * 2, .1f));
  cudaDeviceProp prop;
  cudaGetDeviceProperties(&prop, 0);
  uint32_t *pool = put(std::vector<uint32_t>(prop.multiProcessorCount * QUEUE_DEPTH + 3));
  const int shm = int(prop.sharedMemPerBlockOptin) - 1024;
  double *dd_pool;
  cudaMalloc(&dd_pool, sizeof(double) * prop.multiProcessorCount * 101250 * (shm / (45 * 1024)));
  auto pairs = [&](int g, int h) {
    std::vector<uint32_t> p;
    for (int i = 0; i < natm; ++i) for (int j = 0; j < (g == h ? i + 1 : natm); ++j) p.push_back((g * natm + i) * nbas + h * natm + j);
    return p;
  };
  const double modes[4][2] = {{0, 1}, {.3, 1}, {-.3, 1}, {0, 2}}; // omega, number of density matrices
  int bad = 0;
  for (auto &m : modes) {
    env[PTR_RANGE_OMEGA] = m[0];
    struct Row { double error = 0, ms0 = 0, ms = 0; };
    std::map<std::string, Row> worst;
    for (int i = 0; i < ng; ++i) for (int j = 0; j <= i; ++j) for (int k = 0; k <= i; ++k) for (int l = 0; l <= k; ++l) {
      const int li = G[i].l, lj = G[j].l, lk = G[k].l, ll = G[l].l;
      // _ejk_quartets_scheme of grad/rhf.py
      const int nroots = (li + lj + lk + ll + 1) / 2 + 1, prims = G[i].np * G[j].np;
      const int unit = nroots * (m[0] < 0 ? 4 : 2) + (li + 2) * (lj + 1) * (lk + 2) * (ll + 1) * 3 + 6;
      int nsq = 1;
      while (nsq * 2 <= (shm - prims * 8) / (unit * 8) && nsq < 256) nsq *= 2;
      int scheme[2] = {nsq, 256 / nsq};
      auto ij = pairs(i, j), kl = pairs(k, l);
      uint32_t *a = put(ij), *b = put(kl);
      int s[8] = {i * natm, (i + 1) * natm, j * natm, (j + 1) * natm, k * natm, (k + 1) * natm, l * natm, (l + 1) * natm};
      cudaEvent_t t0, t1;
      cudaEventCreate(&t0); cudaEventCreate(&t1);
      for (int rep = 0; rep < 2; ++rep) { // the first call loads the kernel
      cudaMemset(d_vk, 0, vk.size() * 8);
      cudaEventRecord(t0);
      if (RYS_per_atom_jk_ip1(d_vk, 1., .2, d_dm, int(m[1]), nao, envs, scheme, s, ij.size(), kl.size(), a, b, zero, zero, zero, zero,
                              diffuse, zero, -30.f, 0.f, pool, dd_pool, atm.data(), natm, bas.data(), nbas, env.data())) return 1;
      cudaEventRecord(t1);
      }
      cudaMemcpy(vk.data(), d_vk, vk.size() * 8, cudaMemcpyDeviceToHost);
      float ms; cudaEventElapsedTime(&ms, t0, t1);
      cudaFree(a); cudaFree(b);
      if (write) fwrite(vk.data(), 8, vk.size(), f), fwrite(&ms, 4, 1, f);
      else {
        float ms0;
        if (fread(ref.data(), 8, ref.size(), f) != ref.size() || fread(&ms0, 4, 1, f) != 1) return 2;
        double e = 0, n = 0;
        for (size_t q = 0; q < vk.size(); ++q) {
          const double d = fabs(vk[q] - ref[q]);
          e = d == d ? fmax(e, d) : INFINITY;
          n = fmax(n, fabs(ref[q]));
        }
        char c[16]; sprintf(c, "%d%d%d%d", li, lj, lk, ll);
        auto &w = worst[c];
        w.error = fmax(w.error, e / n); w.ms0 += ms0; w.ms += ms;
      }
    }
    if (write) continue;
    printf("omega %.1f, %.0f density matrices: class, max |dg| / max |g|, ms double -> df64\n", m[0], m[1]);
    double sum0 = 0, sum = 0;
    int c = 0;
    for (auto &w : worst) { printf("  %s %.0e %7.2f -> %7.2f (%.2fx)%s", w.first.c_str(), w.second.error, w.second.ms0, w.second.ms, w.second.ms0 / w.second.ms, ++c % 3 ? "" : "\n"); bad += !(w.second.error < 1e-9), sum0 += w.second.ms0, sum += w.second.ms; }
    printf("\n  all %.1f -> %.1f ms (%.2fx)\n", sum0, sum, sum0 / sum);
  }
  fclose(f);
  printf("%s, %d classes over 1e-9, cuda: %s\n", write ? "written" : "compared", bad, cudaGetErrorString(cudaGetLastError()));
}
