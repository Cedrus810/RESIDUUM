#pragma once
// When is a product of host matrices faster on the GPU? A measured time model, written by
// tools/autotune/fit_host.py. Pure host functions.
#include <cstdint>
#include <string>
namespace residuum::host {
struct Fingerprint { // of the CPU side
  std::string cpu, blas; // model name; file name of the BLAS library
  int threads = 0;       // that the BLAS may use
};
struct HostTuning {
  Fingerprint where;
  std::string device, version; // GPU model, version of this library
  double gpu[5]; // ms: call, element of op(A) and op(B), element of C, multiply-add,
                 // element of C that is uploaded because beta is not 0
  double cpu[2]; // ms: call, multiply-add
};
// blas: any function of the original BLAS.
Fingerprint fingerprint(const void *blas);
// 0 = ok, 1 = cannot be read, 2 = not a complete data file of this format.
int load(const char *path, HostTuning *out);
inline bool gpu_is_faster(const HostTuning &t, int64_t m, int64_t n, int64_t k, bool beta) {
  const double x = double(m), y = double(n), z = double(k);
  return t.gpu[0] + t.gpu[1] * (x + y) * z + t.gpu[2] * x * y + t.gpu[3] * x * y * z +
             (beta ? t.gpu[4] * x * y : 0) <
         t.cpu[0] + t.cpu[1] * x * y * z;
}
} // namespace residuum::host
