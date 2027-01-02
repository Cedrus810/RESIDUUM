#!/usr/bin/env bash
# gpu-host, repo root: after a change of dgemm.cu only, relink what depends on it.
set -eo pipefail
C=/usr/local/cuda-13.4 O=build_t23; F="-O3 -std=c++20 -arch=sm_120 --expt-relaxed-constexpr --expt-extended-lambda -Isrc -Iinclude -Itests -Ithird_party/cutlass/include"
$C/bin/nvcc $F -c src/blas/gemm/dgemm.cu -o $O/obj/dgemm.o
pids=(); for t in test_batched test_runtime test_contract test_fallback test_dgemm_shapes test_epilogue; do $C/bin/nvcc $F tests/gpu/$t.cu $O/obj/*.o -lcublas -o $O/$t & pids+=($!); done
for p in "${pids[@]}"; do wait "$p"; done; echo relinked
