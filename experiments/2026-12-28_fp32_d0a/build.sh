#!/usr/bin/env bash
# build.sh smoke|sm120 OUTDIR [CUDA]. OUTDIR on a local disk.
set -eo pipefail
cd "$(dirname "$0")/../.."
out=${2:?output directory}; cuda=${3:-/opt/cuda}; mkdir -p "$out"
flags=(-std=c++20 -O3 -ftz=false -fmad=false)
src=benchmarks/micro/fp32_increment.cu
"$cuda/bin/nvcc" -std=c++20 -O3 benchmarks/gemm/sgemm_shapes.cu -lcublas -o "$out/sgemm" &
if [[ $1 == smoke ]]; then
  "$cuda/bin/nvcc" "${flags[@]}" -arch=sm_75 -DSMOKE_SM75 $src -o "$out/inc75"
else
  "$cuda/bin/nvcc" "${flags[@]}" -gencode=arch=compute_120a,code=sm_120a -split-compile=8 -Xptxas=-v $src -o "$out/inc120"
  "$cuda/bin/cuobjdump" -sass "$out/inc120" > "$out/inc120.sass"
fi
wait $!
