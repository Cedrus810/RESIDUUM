#!/usr/bin/env bash
# gpu-host, repo root, GPU to itself: the version after the optimization list (build_opt) by
# docs/bench_protocol.md. Resumes: repeat the same command.
B=build_opt O=experiments/2026-12-23_opt_protocol/out; mkdir -p $O
say() { echo "$(date '+%F %T') $*"; }
[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] || { say "GPU in use, not started"; exit 1; }
say "real matrices"; bash benchmarks/run_protocol.sh real $B $O/real logs_mid/L.bin; say "rc=$?"
say "DGEMM"; bash benchmarks/run_protocol.sh synthetic $B $O/dgemm 2048 4096 8192; say "rc=$?"
say "ZGEMM"; bash benchmarks/run_protocol.sh complex $B $O/zgemm 2048 4096 8192; say "rc=$?"
say finished
