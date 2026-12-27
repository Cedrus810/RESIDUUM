#!/usr/bin/env bash
cd "$(dirname "$0")/../.."; D=experiments/2026-12-22_phi2_bound
PY=/path/to/miniforge3/envs/env/bin/python
export OPENBLAS_NUM_THREADS=10 MKL_NUM_THREADS=10 OMP_NUM_THREADS=10
for a in "8192 2 1" "8192 2 2" "8192 4 1"; do $PY -B $D/zoom_bits.py $a > "$D/raw/zoom_${a// /_}.log" 2>&1 & done
for a in "2048 2 1" "2048 4 1" "2048 normal 1" "4096 2 1" "4096 4 1" "4096 normal 1"; do $PY -B $D/zoom_bits.py $a; done > $D/raw/zoom_small.log 2>&1 &
wait
