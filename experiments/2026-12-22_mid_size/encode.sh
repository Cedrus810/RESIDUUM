#!/usr/bin/env bash
# gpu-host, repo root, GPU free: the new encoders and the column scan. Two calls, each about a
# minute: encode.sh time | test. Baseline: build_rows. Stops nothing, only records who else ran.
set -o pipefail
C=/usr/local/cuda-13.4 O=build_enc L=logs_enc; export LD_LIBRARY_PATH=$C/lib64; mkdir -p $L
others() { echo "others: [$(nvidia-smi --query-compute-apps=pid,name --format=csv,noheader)] $(pgrep -af 'gmx mdrun')"; }
case $1 in
time)
  bash experiments/2026-12-22_mid_size/build.sh $O build_rows 2>&1 | grep -E "rror|built" || exit 1
  others; $O/probe_encode | tee $L/probe_encode.csv
  for v in build_rows $O; do echo "== $v"; $v/bench_loop logs_mid/L.bin | tee $L/loop_$v.log | grep -E "residuum|gemmul8|stages|checksum"; done; others ;;
test)
  others; p=()
  for t in test_contract test_batched test_modgemm test_modgemm_tma test_runtime test_v0 test_abook_m1 test_dgemm_shapes test_epilogue test_matrix; do
    ( timeout 90 $O/$t > $L/$t.log 2>&1; echo "$t rc=$?" ) & p+=($!); done
  ( $O/probe_pack check > $L/probe_pack.log 2>&1; echo "probe_pack rc=$?" ) & p+=($!); wait "${p[@]}"
  $O/test_fallback > $L/test_fallback.log 2>&1; echo "test_fallback (alone) rc=$?" ;;
esac
