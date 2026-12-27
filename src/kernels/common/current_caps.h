#pragma once
// Capabilities of the current device; the planner only needs the architecture.
#include "kernels/common/device_caps.h"
#include <cuda_runtime.h>
namespace residuum {
inline bool current_caps(DeviceCaps *caps) {
  int dev = 0;
  *caps = {};
  return !cudaGetDevice(&dev) &&
         !cudaDeviceGetAttribute(&caps->sm_major, cudaDevAttrComputeCapabilityMajor, dev) &&
         !cudaDeviceGetAttribute(&caps->sm_minor, cudaDevAttrComputeCapabilityMinor, dev);
}
} // namespace residuum
