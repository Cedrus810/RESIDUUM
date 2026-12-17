#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#define CUDA(call)                                                             \
  do {                                                                         \
    auto err = (call);                                                         \
    if (err != cudaSuccess) {                                                  \
      fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #call,             \
              cudaGetErrorString(err));                                        \
      exit(2);                                                                 \
    }                                                                          \
  } while (0)
namespace micro {
enum Kind { F16, HalfAcc, BF16, TF32, E4, E5, S8, S4, MX8, MX4 };
struct Acc {
  unsigned x[4];
};
// The diagnostic tiles repeat a K-vector along all A rows and all B columns.
// Each lane supplies two packed K segments per operand.
template <int T>
__device__ __forceinline__ void step(Acc &d, unsigned a, unsigned b, unsigned x,
                                     unsigned y, unsigned sa = 127,
                                     unsigned sb = 127) {
#define ARGS "{%0,%1,%2,%3},{%4,%4,%5,%5},{%6,%7},{%0,%1,%2,%3};"
#define REG "+r"(d.x[0]), "+r"(d.x[1]), "+r"(d.x[2]), "+r"(d.x[3])
#define MMA(op)                                                                \
  asm volatile("mma.sync.aligned.m16n8" op " " ARGS                            \
               : REG                                                           \
               : "r"(a), "r"(b), "r"(x), "r"(y))
  if constexpr (T == F16)
    MMA("k16.row.col.f32.f16.f16.f32");
  if constexpr (T == BF16)
    MMA("k16.row.col.f32.bf16.bf16.f32");
  if constexpr (T == TF32)
    MMA("k8.row.col.f32.tf32.tf32.f32");
  if constexpr (T == E4)
    MMA("k32.row.col.f32.e4m3.e4m3.f32");
  if constexpr (T == E5)
    MMA("k32.row.col.f32.e5m2.e5m2.f32");
  if constexpr (T == S8)
    MMA("k32.row.col.s32.s8.s8.s32");
  if constexpr (T == S4)
    MMA("k64.row.col.s32.s4.s4.s32");
  if constexpr (T == HalfAcc)
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
                 "{%0,%1},{%2,%2,%3,%3},{%4,%5},{%0,%1};"
                 : "+r"(d.x[0]), "+r"(d.x[1])
                 : "r"(a), "r"(b), "r"(x), "r"(y));
#ifdef RESIDUUM_BLOCK_SCALE
#define MX(op)                                                                 \
  asm volatile(                                                                \
      "mma.sync.aligned.m16n8" op                                              \
      " {%0,%1,%2,%3},{%4,%4,%5,%5},{%6,%7},{%0,%1,%2,%3},%8,{0,0},%9,{0,0};"  \
      : REG                                                                    \
      : "r"(a), "r"(b), "r"(x), "r"(y), "r"(sa), "r"(sb))
  if constexpr (T == MX8)
    MX("k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32."
       "ue8m0");
  if constexpr (T == MX4)
    MX("k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32."
       "ue8m0");
#undef MX
#else
  static_assert(T != MX8 && T != MX4);
#endif
#undef ARGS
#undef MMA
#undef REG
}
} // namespace micro
