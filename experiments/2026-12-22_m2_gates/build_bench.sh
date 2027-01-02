#!/usr/bin/env bash
# Benchmarks and contract matrix of the M2 gates, linked to the objects of build_batched. Repo root, gpu-host.
# GEMMul8 first: make -j8 BACKEND=cuda CUDA_PATH=/usr/local/cuda-13.4 GPU_ARCH=120 OPS=gemm
set -eo pipefail
OUT=${1:?out dir} OBJ=${2:-build_batched/obj} C=/usr/local/cuda-13.4 G=third_party/GEMMul8
F="-O3 -std=c++20 -arch=sm_120 --expt-relaxed-constexpr --expt-extended-lambda -Isrc -Iinclude -I$G/include"
mkdir -p "$OUT"; pids=()
g++ -O3 -march=native -std=gnu++20 -c benchmarks/gemm/sample_error.cpp -o "$OUT/sample_error.o"
$C/bin/nvcc $F benchmarks/gemm/crossover.cu "$OBJ"/*.o -lcublas -lnvidia-ml -o "$OUT/crossover" & pids+=($!)
$C/bin/nvcc $F benchmarks/gemm/bench_gemmul8.cu "$OBJ"/*.o "$OUT/sample_error.o" $G/lib/libgemmul8.a -lcublas -lcublasLt -lcuda -lnvidia-ml -ldl -o "$OUT/bench_gemmul8" & pids+=($!)
$C/bin/nvcc $F -Itests tests/contract_suite/test_matrix.cu "$OBJ"/*.o -lcublas -o "$OUT/test_matrix" & pids+=($!)
for p in "${pids[@]}"; do wait "$p"; done; echo "built $OUT"
