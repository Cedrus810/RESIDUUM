#!/usr/bin/env bash
# Build the M2 Task 19 (SyncPlan part) GPU tests on gpu-host (run from the synced repo root).
# Usage: bash experiments/2026-12-22_m2_task19_sync/build.sh OUT_DIR [KERNEL_OBJ_DIR]
# KERNEL_OBJ_DIR: reuse the objects of src/kernels/sm120 and epilogue.cu, which
# Task 18 and 19 did not change (fused_v1.cu alone compiles for about 3 minutes).
set -eo pipefail
OUT=${1:?out dir}
KOBJ=${2:-}
NVCC=/usr/local/cuda-13.4/bin/nvcc
FLAGS="-O3 -std=c++20 -arch=sm_120 --expt-relaxed-constexpr -Isrc -Iinclude -Itests -Ithird_party/cutlass/include"
mkdir -p "$OUT/obj"
KERNELS="src/kernels/sm120/encode/scan.cu src/kernels/sm120/encode/encode.cu
src/kernels/sm120/int8_gemm/modgemm.cu src/kernels/sm120/crt_v0/crt_pack.cu
src/kernels/sm120/crt_fused/fused_v1.cu src/blas/gemm/epilogue.cu"
SRCS="src/blas/gemm/dgemm_m1.cu src/blas/gemm/dgemm.cu
src/dispatcher/features/scan_stats.cu src/kernels/native/cublas_native.cu"
pids=()
bg() { "$@" & pids+=($!); }
cu() { $NVCC $FLAGS -Xptxas -v -c "$1" -o "$2" > "$2.ptxas.log" 2>&1 || { cat "$2.ptxas.log"; return 1; }; }
join() { for p in "${pids[@]}"; do wait "$p"; done; pids=(); }
for f in $KERNELS; do
  o="$OUT/obj/$(basename "$f" .cu).o"
  if [ -n "$KOBJ" ]; then cp -p "$KOBJ/$(basename "$o")"* "$OUT/obj/"; else bg cu "$f" "$o"; fi
done
for f in $SRCS; do bg cu "$f" "$OUT/obj/$(basename "$f" .cu).o"; done
for f in src/arithmetic/reference/gemm_ref.cpp src/dispatcher/planner/planner.cpp \
         src/dispatcher/planner/certify.cpp tests/common/generators.cpp; do
  bg g++ -O2 -std=c++20 -Wall -Isrc -Iinclude -Itests -c "$f" -o "$OUT/obj/$(basename "$f" .cpp).o"
done
join
for t in test_fallback test_contract test_dgemm_shapes test_epilogue test_v0; do
  bg $NVCC $FLAGS "tests/gpu/$t.cu" "$OUT"/obj/*.o -lcublas -o "$OUT/$t"
done
join
ls -l "$OUT"
