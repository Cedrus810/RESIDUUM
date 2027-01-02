#!/usr/bin/env bash
# Rebuild modgemm and relink every GPU test and benchmark on gpu-host.
# Usage (synced repo root): bash experiments/2026-12-22_modgemm_tma_fulda/build.sh OUT PREV_OBJ_DIR
# PREV_OBJ_DIR supplies the objects whose sources did not change.
set -eo pipefail
OUT=${1:?out dir} PREV=${2:?previous object dir}
NVCC=/usr/local/cuda-13.4/bin/nvcc
FLAGS="-O3 -std=c++20 -arch=sm_120 --expt-relaxed-constexpr --expt-extended-lambda -Isrc -Iinclude -Itests -Ithird_party/cutlass/include"
mkdir -p "$OUT/obj"
cp -p "$PREV"/*.o "$OUT/obj/"; rm -f "$OUT/obj/modgemm.o"
$NVCC $FLAGS -Xptxas -v -c src/kernels/sm120/int8_gemm/modgemm.cu -o "$OUT/obj/modgemm.o" > "$OUT/modgemm.ptxas.log" 2>&1 || { cat "$OUT/modgemm.ptxas.log"; exit 1; }
g++ -O3 -march=native -std=gnu++20 -c benchmarks/gemm/sample_error.cpp -o "$OUT/sample_error.o"
pids=()
for t in test_modgemm_tma test_modgemm test_v0 test_abook_m1 test_dgemm_shapes test_epilogue test_contract test_fallback; do
  $NVCC $FLAGS "tests/gpu/$t.cu" "$OUT"/obj/*.o -lcublas -o "$OUT/$t" & pids+=($!)
done
for b in bench_v0 bench_contract; do
  $NVCC $FLAGS "benchmarks/gemm/$b.cu" "$OUT"/obj/*.o "$OUT/sample_error.o" -lcublas -o "$OUT/$b" & pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
grep -A3 'Compiling entry function.*tma' "$OUT/modgemm.ptxas.log" | grep -oE 'kernelILb[01]E|[0-9]+ bytes spill stores|Used [0-9]+ registers' | paste - - -
