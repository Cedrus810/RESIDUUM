#!/usr/bin/env bash
# Rebuild what the outlier split touches and relink tests / benchmarks on gpu-host.
# Usage (synced repo root): bash experiments/2026-12-22_m2_outlier_split/build.sh OUT PREV_OBJ_DIR
# PREV_OBJ_DIR supplies the objects whose sources did not change.
set -eo pipefail
OUT=${1:?out dir} PREV=${2:?previous object dir}
NVCC=/usr/local/cuda-13.4/bin/nvcc
FLAGS="-O3 -std=c++20 -arch=sm_120 --expt-relaxed-constexpr --expt-extended-lambda -Isrc -Iinclude -Itests -Ithird_party/cutlass/include"
mkdir -p "$OUT/obj"
cp -p "$PREV"/*.o "$OUT/obj/"
pids=()
for f in src/blas/gemm/dgemm.cu src/blas/gemm/dgemm_m1.cu src/dispatcher/features/scan_stats.cu src/dispatcher/features/product_stats.cu src/kernels/sm120/encode/encode.cu src/kernels/sm120/outlier/outlier_pack.cu; do
  o="$OUT/obj/$(basename "$f" .cu).o"; rm -f "$o"
  { $NVCC $FLAGS -Xptxas -v -c "$f" -o "$o" > "$o.log" 2>&1 || { grep -E "error|rror:" "$o.log"; exit 1; }; } & pids+=($!)
done
for f in planner certify; do g++ -O2 -std=c++20 -Isrc -Iinclude -c "src/dispatcher/planner/$f.cpp" -o "$OUT/obj/$f.o" & pids+=($!); done
for p in "${pids[@]}"; do wait "$p"; done
g++ -O3 -march=native -std=gnu++20 -c benchmarks/gemm/sample_error.cpp -o "$OUT/sample_error.o"
pids=()
for t in test_modgemm_tma test_modgemm test_v0 test_abook_m1 test_dgemm_shapes test_epilogue test_contract test_fallback; do
  $NVCC $FLAGS "tests/gpu/$t.cu" "$OUT"/obj/*.o -lcublas -o "$OUT/$t" & pids+=($!)
done
for b in bench_v0 bench_contract; do
  $NVCC $FLAGS "benchmarks/gemm/$b.cu" "$OUT"/obj/*.o "$OUT/sample_error.o" -lcublas -o "$OUT/$b" & pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
for f in outlier_pack scan_stats encode; do echo "$f: $(grep -oE "[0-9]+ bytes spill stores|Used [0-9]+" "$OUT/obj/$f.o.log" | paste -sd" ")"; done
