#!/usr/bin/env bash
# Build the M2 Task 16/17 GPU tests on gpu-host (run from the synced repo root).
# Usage: bash experiments/2026-12-21_m2_task16_17/build.sh OUT_DIR
set -eo pipefail
OUT=${1:?out dir}
NVCC=/usr/local/cuda-13.4/bin/nvcc
FLAGS="-O3 -std=c++20 -arch=sm_120 --expt-relaxed-constexpr -Isrc -Itests -Ithird_party/cutlass/include"
mkdir -p "$OUT/obj"
SRCS="src/kernels/sm120/encode/scan.cu src/kernels/sm120/encode/encode.cu
src/kernels/sm120/int8_gemm/modgemm.cu src/kernels/sm120/crt_v0/crt_pack.cu
src/kernels/sm120/crt_fused/fused_v1.cu src/blas/gemm/dgemm_m1.cu
src/blas/gemm/dgemm.cu src/blas/gemm/epilogue.cu"
OBJS=""
for f in $SRCS; do
  o="$OUT/obj/$(basename "$f" .cu).o"
  OBJS="$OBJS $o"
  $NVCC $FLAGS -Xptxas -v -c "$f" -o "$o" > "$o.ptxas.log" 2>&1 &
done
g++ -O2 -std=c++20 -Isrc -c src/arithmetic/reference/gemm_ref.cpp -o "$OUT/obj/gemm_ref.o" &
wait
OBJS="$OBJS $OUT/obj/gemm_ref.o"
for t in test_dgemm_shapes test_epilogue test_v0; do
  $NVCC $FLAGS "tests/gpu/$t.cu" $OBJS -o "$OUT/$t" &
done
wait
cat "$OUT"/obj/*.ptxas.log
ls -l "$OUT"
