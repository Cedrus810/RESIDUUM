#!/usr/bin/env bash
# gpu-host, repo root. One after another: each timing waits for a quiet GPU by itself.
export LD_LIBRARY_PATH=/usr/local/cuda-13.4/lib64
B=build_gates L=logs_gates; mkdir -p $L
$B/crossover > $L/crossover.csv 2> $L/crossover.err; echo "crossover rc=$?"
for n in 4096 8192 2048; do $B/bench_gemmul8 $n > $L/gemmul8_$n.csv 2> $L/gemmul8_$n.err; echo "gemmul8 $n rc=$?"; done
