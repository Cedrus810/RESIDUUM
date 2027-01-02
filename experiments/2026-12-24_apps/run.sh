#!/usr/bin/env bash
# gpu-host, repo root, GPU alone: gpu4pyscf under every method (benchmarks/run_protocol.sh app).
# Diffuse functions and a heavy element first, one round: does the energy or the number of SCF
# cycles change? Then the DF-MP2 of docs/bench_protocol.md, three rounds. Resumes.
export PYENV=/path/to/miniforge3/envs/pyscf-env LIMIT=1500; D=experiments/2026-12-24_apps/raw B=${1:-build_sk}
app() { bash benchmarks/run_protocol.sh app $B $D "$@"; }
export METHODS="native@cutensor residuum@cutensor emulated-eager@cutensor gemmul8-15@cutensor gemmul8-20@cutensor"
app mp2_8w_augtz 1 python -B benchmarks/application/df_scf.py 8 mp2 aug-cc-pvtz
app mp2_4ch3i_tzvppd 1 python -B benchmarks/application/df_scf.py 4 mp2 def2-tzvppd ch3i
unset METHODS
app mp2_16w 3 python -B benchmarks/application/df_scf.py 16 mp2 def2-tzvpp
echo "finished $(date '+%F %T')"
