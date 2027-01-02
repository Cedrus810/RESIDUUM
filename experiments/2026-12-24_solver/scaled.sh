#!/usr/bin/env bash
# gpu-host, repo root, GPU alone: scaled.sh [BUILD [BEFORE]]. Panels with scales of their own
# (ADR-0017): the Markov problems with every kind of method, then ordinary matrices with this
# build and the one before it, three alternating rounds.
B=${1:-build_sk} OLD=${2:-build_opt} D=experiments/2026-12-24_solver/raw; export LD_LIBRARY_PATH=/usr/local/cuda-13.4/lib64
busy() { nvidia-smi --query-compute-apps=pid,name --format=csv,noheader; }
[ -z "$(busy)" ] || { echo "GPU in use: $(busy)"; exit 1; }
export METHODS=native,residuum,residuum_one_scale,cublas_emulated,gemmul8_int8_15_fast,gemmul8_int8_20_fast,gemmul8_fp8_15_fast
for p in "2048 15 22" "2048 30 22" "2048 45 22" "2048 60 22" "4096 30 24" "4096 60 24"; do set -- $p
  $B/solver markov $1 $2 $3 > $D/final_$1_b$2_q$3.csv 2>&1; echo "markov $p rc=$? $(busy | grep -v solver)"; done
for r in 1 2 3; do for v in $OLD $B; do for n in 2048 4096; do
  $v/bench_versions dgemm $n 5 > $D/versions_${v}_${n}_$r.csv 2>&1 || echo "$v $n failed"; done; done; done
echo "finished $(busy)"
