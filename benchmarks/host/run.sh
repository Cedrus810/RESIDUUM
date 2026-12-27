#!/usr/bin/env bash
# When is the GPU faster for host matrices? Repo root, GPU idle.
#   run.sh DIR OUT BLAS_LIBRARY [CBLAS_FUNCTION]
# DIR holds libresiduum_blas_lp64.so (tests/host_blas/build.sh). Set OPENBLAS_NUM_THREADS to
# what the programs will use: the result only holds for that number.
# Writes OUT/{cpu,gpu}.csv, OUT/log.jsonl and the data file OUT/tuning.txt.
set -eo pipefail
D=$(realpath "$1") O=$2 L=$(realpath "$3") f=${4:-cblas_dgemm}; mkdir -p "$O"; O=$(realpath "$O")
[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] || { echo "the GPU is in use"; exit 1; }
g++ -O2 -std=gnu++20 -DCBLAS="$f" benchmarks/host/breakeven.cpp "$L" -Wl,-rpath,"$(dirname "$L")" -o "$O/breakeven"
rm -f "$O/log.jsonl"
"$O/breakeven" > "$O/cpu.csv"
LD_PRELOAD="$D/libresiduum_blas_lp64.so" RESIDUUM_HOST=1 RESIDUUM_HOST_FORCE=1 RESIDUUM_HOST_LOG="$O/log.jsonl" "$O/breakeven" > "$O/gpu.csv"
others=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader); [ -z "$others" ] || echo "WARNING: another process is on the GPU now"
python3 -c 'import numpy' 2> /dev/null || { echo "measured; no numpy here: run tools/autotune/fit_host.py on $O elsewhere"; exit 0; }
python3 -B tools/autotune/fit_host.py "$O/cpu.csv" "$O/gpu.csv" "$O/log.jsonl" > "$O/tuning.txt" 2> "$O/fit.txt"; cat "$O/fit.txt"
