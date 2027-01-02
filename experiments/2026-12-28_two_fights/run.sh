#!/usr/bin/env bash
# gpu-host, repo root. Two comparisons in the same processes:
#   1. residuum_fixed (15 moduli) against GEMMul8 INT8 15 moduli fast
#   2. residuum (no less accurate than native) against cuBLAS native and emulation
# residuum_proved is the contract that was the default before. As docs/bench_protocol.md, but
# without 90 s of heating per process: the GPU is busy all the time and the methods alternate.
# Resumes: repeat the command.
O=experiments/2026-12-28_two_fights/out/dgemm; mkdir -p $O
export LD_LIBRARY_PATH=/usr/local/cuda-13.4/lib64
export PROTOCOL_METHODS="residuum residuum_fixed residuum_proved cublas_emulated cublas_native gemmul8_int8:15:1"
rc=0
for n in 2048 4096 8192; do for q in 0 1 2; do
  echo "== $(date '+%F %T') n=$n process=$q, no heating" >> $O/run.log
  build_nl/bench_protocol $O/results.csv $n $q 0 2>> $O/run.log || rc=1
done; done
echo "$(date '+%F %T') finished rc=$rc"
