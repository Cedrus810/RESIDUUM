#!/usr/bin/env bash
# On gpu-host, synced repo root: bash experiments/2026-12-22_phi2_bound/build.sh OUT PREV_OBJ_DIR
set -eo pipefail
OUT=${1:?out dir} PREV=${2:?previous object dir}
NVCC=/usr/local/cuda-13.4/bin/nvcc
FLAGS="-O3 -std=c++20 -arch=sm_120 --expt-relaxed-constexpr --expt-extended-lambda -Isrc -Iinclude -Itests -Ithird_party/cutlass/include"
mkdir -p "$OUT/obj"; cp -p "$PREV"/*.o "$OUT/obj/"
par() { local p; for p in "${pids[@]}"; do wait "$p"; done; pids=(); }
pids=()
for f in src/blas/gemm/dgemm src/dispatcher/features/scan_stats src/dispatcher/features/product_stats src/kernels/sm120/crt_v0/crt_pack src/kernels/sm120/outlier/outlier_pack src/kernels/sm120/strassen/strassen; do
  o="$OUT/obj/$(basename $f).o"; { $NVCC $FLAGS -Xptxas -v -c $f.cu -o "$o" > "$o.log" 2>&1 || { grep -E "rror:" "$o.log"; exit 1; }; } & pids+=($!)
done
for f in planner certify; do g++ -O2 -std=c++20 -Isrc -Iinclude -c src/dispatcher/planner/$f.cpp -o "$OUT/obj/$f.o" & pids+=($!); done
g++ -O3 -march=native -std=gnu++20 -c benchmarks/gemm/sample_error.cpp -o "$OUT/sample_error.o" & pids+=($!)
par
for t in test_v0 test_abook_m1 test_contract test_fallback test_dgemm_shapes test_epilogue; do $NVCC $FLAGS tests/gpu/$t.cu "$OUT"/obj/*.o -lcublas -o "$OUT/$t" & pids+=($!); done
$NVCC $FLAGS benchmarks/gemm/bench_contract.cu "$OUT"/obj/*.o "$OUT/sample_error.o" -lcublas -lnvidia-ml -o "$OUT/bench_contract" & pids+=($!)
par
grep -hoE "[0-9]+ bytes spill stores|Used [0-9]+ registers" "$OUT/obj/product_stats.o.log" | paste -sd" "
