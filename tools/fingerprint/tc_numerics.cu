#include "atoms.cuh"
#include <vector>
using namespace micro;
struct Op {
  unsigned a[8], b[8], sa, sb;
};
struct Input {
  Op ops[2];
  unsigned init;
};
static_assert(sizeof(Input) == 37 * 4);
struct Answer {
  unsigned first, last, bad;
};
template <int T> __global__ void run(const Input *in, Answer *out) {
  int i = blockIdx.x, lane = threadIdx.x % 4;
  unsigned init = in[i].init;
  if constexpr (T == HalfAcc)
    init *= 65537u;
  Acc d{{init, init, init, init}};
  unsigned answer[2], bad = 0;
  for (int j = 0; j < 2; ++j) {
    const auto &op = in[i].ops[j];
    step<T>(d, op.a[lane], op.a[lane + 4], op.b[lane], op.b[lane + 4], op.sa,
            op.sb);
    unsigned ref = __shfl_sync(0xffffffff, d.x[0], 0);
    if constexpr (T == HalfAcc) {
      bad |= (ref >> 16) != (ref & 65535u) || d.x[0] != ref || d.x[1] != ref;
      answer[j] = ref & 65535u;
    } else {
      for (unsigned v : d.x)
        bad |= v != ref;
      answer[j] = ref;
    }
  }
  unsigned mask = __ballot_sync(0xffffffff, bad);
  if (!threadIdx.x)
    out[i] = {answer[0], answer[1], mask};
}
int main() {
  CUDA(cudaSetDevice(0));
  for (int t = 0; t <= MX4; ++t) {
    unsigned n;
    if (fread(&n, 4, 1, stdin) != 1 || !n || n > 100000)
      return 3;
    std::vector<Input> in(n);
    std::vector<Answer> out(n);
    if (fread(in.data(), sizeof(Input), n, stdin) != n)
      return 4;
    Input *a;
    Answer *b;
    CUDA(cudaMalloc(&a, n * sizeof(Input)));
    CUDA(cudaMalloc(&b, n * sizeof(Answer)));
    CUDA(cudaMemcpy(a, in.data(), n * sizeof(Input), cudaMemcpyHostToDevice));
#define CASE(x)                                                                \
  case x:                                                                      \
    run<x><<<n, 32>>>(a, b);                                                   \
    break
    switch (t) {
      CASE(F16);
      CASE(HalfAcc);
      CASE(BF16);
      CASE(TF32);
      CASE(E4);
      CASE(E5);
      CASE(S8);
      CASE(S4);
      CASE(MX8);
      CASE(MX4);
    }
#undef CASE
    CUDA(cudaGetLastError());
    CUDA(cudaMemcpy(out.data(), b, n * sizeof(Answer), cudaMemcpyDeviceToHost));
    CUDA(cudaFree(a));
    CUDA(cudaFree(b));
    if (fwrite(out.data(), sizeof(Answer), n, stdout) != n)
      return 5;
  }
}
