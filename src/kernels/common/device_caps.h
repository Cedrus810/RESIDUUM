#pragma once
#include <cstddef>
#include <cstdint>
namespace residuum {
struct DeviceCaps {
  int sm_major, sm_minor, num_sms, max_threads_per_block, max_regs_per_sm_proxy;
  size_t smem_per_block_default, smem_per_block_optin, smem_per_sm;
  size_t total_mem, free_mem;
  bool mma_s8_m16n8k32;
};
struct ProbeCase {
  int32_t expected[128], actual[128];
};
struct ProbeReport {
  ProbeCase cases[3];
};
// Synchronous diagnostic. Returns a CUDA status, or -1 for a wrong answer.
int query_device_caps(int device, DeviceCaps *out);
int probe_device(int device, DeviceCaps *out, ProbeReport *report);
} // namespace residuum
