#!/usr/bin/env bash
# build.sh smoke|sm120 OUTDIR [CUDA]. OUTDIR on a local disk.
set -eo pipefail
cd "$(dirname "$0")/../.."
out=${2:?output directory}; cuda=${3:-/opt/cuda}; mkdir -p "$out"
src=benchmarks/gemm/bench_fp32_budget.cu
if [[ $1 == smoke ]]; then
  "$cuda/bin/nvcc" -std=c++20 -O3 -arch=sm_75 "$src" -lcublas -o "$out/fp32_budget75"
else
  "$cuda/bin/nvcc" -std=c++20 -O3 -gencode=arch=compute_120a,code=sm_120a -Xptxas=-v \
    "$src" -lcublas -o "$out/fp32_budget120"
fi
