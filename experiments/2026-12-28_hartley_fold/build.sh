#!/usr/bin/env bash
# build.sh ARCH OUTDIR [CUDA] [MESH:MODES ...], one binary per mesh, compiled in parallel. OUTDIR on a local disk.
set -eo pipefail
cd "$(dirname "$0")/../.."
arch=${1:?sm_75 or sm_120}; out=${2:?output directory}; cuda=${3:-/opt/cuda}; mkdir -p "$out"
cases=("${@:4}"); [[ ${#cases[@]} -gt 0 ]] || cases=(96:40 128:59 192:79)
pids=()
for c in "${cases[@]}"; do
  n=${c%:*}
  "$cuda/bin/nvcc" -std=c++20 -O3 -arch="$arch" -Xptxas=-v -DMESH="$n" -DMODES="${c#*:}" \
    benchmarks/gemm/bench_hartley.cu -lcublas -lcufft -o "$out/hartley$n" > "$out/build$n.log" 2>&1 &
  pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
