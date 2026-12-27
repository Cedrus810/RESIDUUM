#include "host_tuning.h"
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <dlfcn.h>
#include <fstream>
#include <sched.h>
namespace residuum::host {
Fingerprint fingerprint(const void *blas) {
  Fingerprint f;
  std::ifstream info("/proc/cpuinfo");
  for (std::string l; f.cpu.empty() && std::getline(info, l);)
    if (l.rfind("model name", 0) == 0 && l.find(": ") != std::string::npos)
      f.cpu = l.substr(l.find(": ") + 2);
  Dl_info i{};
  if (dladdr(blas, &i) && i.dli_fname) {
    f.blas = i.dli_fname;
    f.blas = f.blas.substr(f.blas.find_last_of('/') + 1);
  }
  // What the BLAS libraries go by, unless the program sets the number itself.
  for (const char *name : {"OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"})
    if (const char *v = getenv(name); v && atoi(v) > 0) {
      f.threads = atoi(v);
      return f;
    }
  cpu_set_t set;
  if (!sched_getaffinity(0, sizeof set, &set))
    f.threads = CPU_COUNT(&set);
  return f;
}
static bool numbers(const std::string &s, double *x, int n) {
  const char *p = s.data(), *end = p + s.size();
  for (int i = 0; i < n; ++i) {
    if (i && (p == end || *p++ != ' '))
      return false;
    const auto [next, error] = std::from_chars(p, end, x[i]);
    if (error != std::errc{} || !std::isfinite(x[i]) || x[i] < 0)
      return false;
    p = next;
  }
  return p == end;
}
int load(const char *path, HostTuning *out) {
  std::ifstream in(path);
  if (!in)
    return 1;
  HostTuning t{};
  std::string line;
  if (!std::getline(in, line) || line != "residuum-host-tuning 1")
    return 2;
  int seen = 0;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#')
      continue;
    const size_t cut = line.find(' ');
    if (cut == std::string::npos)
      return 2;
    const std::string key = line.substr(0, cut), value = line.substr(cut + 1);
    double threads;
    if (key == "device")
      t.device = value, seen |= 1;
    else if (key == "version")
      t.version = value, seen |= 2;
    else if (key == "cpu")
      t.where.cpu = value, seen |= 4;
    else if (key == "blas")
      t.where.blas = value, seen |= 8;
    else if (key == "threads" && numbers(value, &threads, 1))
      t.where.threads = int(threads), seen |= 16;
    else if (key == "gpu_ms" && numbers(value, t.gpu, 5))
      seen |= 32;
    else if (key == "cpu_ms" && numbers(value, t.cpu, 2))
      seen |= 64;
    else
      return 2;
  }
  if (seen != 127)
    return 2;
  *out = t;
  return 0;
}
} // namespace residuum::host
