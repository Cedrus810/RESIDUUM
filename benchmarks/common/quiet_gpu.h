#pragma once
// Timing on a GPU that other people use as well: wait until no other compute
// process is on device 0, and tell afterwards whether one has appeared.
// Link with -lnvidia-ml.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <nvml.h>
#include <thread>
#include <unistd.h>
#include <vector>
inline bool gpu_shared() {
  static const nvmlDevice_t dev = [] {
    nvmlDevice_t d;
    if (nvmlInit_v2() || nvmlDeviceGetHandleByIndex_v2(0, &d))
      fprintf(stderr, "NVML unavailable\n"), exit(1);
    return d;
  }();
  std::vector<nvmlProcessInfo_t> p(64);
  unsigned n = 64;
  if (nvmlDeviceGetComputeRunningProcesses_v3(dev, &n, p.data()))
    fprintf(stderr, "NVML process query failed\n"), exit(1);
  for (unsigned i = 0; i < n; ++i)
    if (p[i].pid != unsigned(getpid()))
      return true;
  return false;
}
// Repeats timed() until no other process was there before and after it.
template <class F> auto on_quiet_gpu(F &&timed) {
  for (;;) {
    while (gpu_shared())
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
    auto result = timed();
    if (!gpu_shared())
      return result;
    fprintf(stderr, "GPU shared, timing repeated\n");
  }
}
