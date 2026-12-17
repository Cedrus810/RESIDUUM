#include "kernels/common/device_caps.h"
#include <cstdio>
#include <cublas_v2.h>
#include <cuda_runtime.h>
int main() {
  residuum::DeviceCaps c{};
  residuum::ProbeReport report{};
  int status = residuum::probe_device(0, &c, &report);
  if (status > 0) {
    fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(cudaError_t(status)));
    return 2;
  }
  char bus[32];
  if (cudaDeviceGetPCIBusId(bus, sizeof(bus), 0) != cudaSuccess)
    return 3;
  int major, minor, patch;
  if (cublasGetProperty(MAJOR_VERSION, &major) != CUBLAS_STATUS_SUCCESS ||
      cublasGetProperty(MINOR_VERSION, &minor) != CUBLAS_STATUS_SUCCESS ||
      cublasGetProperty(PATCH_LEVEL, &patch) != CUBLAS_STATUS_SUCCESS)
    return 4;
  printf("{\"pci_bus\":\"%s\",\"cublas\":\"%d.%d.%d\",\"cuda_headers\":%d,",
         bus, major, minor, patch, CUDART_VERSION);
#define FIELD(name)                                                            \
  printf("\"" #name "\":%lld,", static_cast<long long>(c.name))
  FIELD(sm_major);
  FIELD(sm_minor);
  FIELD(num_sms);
  FIELD(max_threads_per_block);
  FIELD(max_regs_per_sm_proxy);
  FIELD(smem_per_block_default);
  FIELD(smem_per_block_optin);
  FIELD(smem_per_sm);
  FIELD(total_mem);
  FIELD(free_mem);
#undef FIELD
  printf("\"mma_s8_m16n8k32\":%s,\"seed\":181,\"cases\":[",
         c.mma_s8_m16n8k32 ? "true" : "false");
  auto array = [](const int32_t *x) {
    for (int i = 0; i < 128; ++i)
      printf("%s%d", i ? "," : "", x[i]);
  };
  for (int i = 0; i < 3; ++i) {
    printf("%s{\"expected\":[", i ? "," : "");
    array(report.cases[i].expected);
    printf("],\"actual\":[");
    array(report.cases[i].actual);
    printf("]}");
  }
  puts("]}");
  return status ? 1 : 0;
}
