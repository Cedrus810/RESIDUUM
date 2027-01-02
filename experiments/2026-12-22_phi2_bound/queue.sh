#!/usr/bin/env bash
# On gpu-host, repo root: B=build_scan L=logs_scan bash .../queue.sh   Most wanted case first.
export LD_LIBRARY_PATH=/usr/local/cuda-13.4/lib64; mkdir -p $L/bench
build_probe/probe_scan > $L/scan.log 2>&1
for c in "8192 2" "8192 3" "8192 1" "8192 0" "4096 2" "4096 3" "4096 1" "4096 0" "2048 2" "2048 3" "2048 1" "2048 0"; do
  f=$L/bench/${c/ /_d}; $B/bench_contract $c > $f.csv 2> $f.log; grep -E "cublas_emul|NativeCompat" $f.csv
done
for n in 8192 16384; do build_probe/probe_strassen_fused $n 0.6 2>&1; done
echo QUEUE DONE
