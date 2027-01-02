#!/usr/bin/env bash
# On gpu-host, repo root. `test`: correctness (short, may share the GPU).
# `bench`: every timing waits for a quiet GPU by itself.
set -o pipefail
B=build_t19rt L=logs_t19rt; export LD_LIBRARY_PATH=/usr/local/cuda-13.4/lib64; mkdir -p $L
run() { local n=$1; shift; timeout 100 "$@" > $L/$n.log 2>&1; echo "$n rc=$? | $(tail -n1 $L/$n.log | cut -c1-120)"; }
if [ "$1" = test ]; then
  for t in test_runtime test_contract test_dgemm_shapes test_epilogue test_v0 test_abook_m1; do run $t $B/$t & done
  for t in test_runtime test_contract test_fallback; do run memcheck_$t /usr/local/cuda-13.4/bin/compute-sanitizer --tool memcheck $B/$t --memcheck & done
  wait; run test_fallback $B/test_fallback; exit
fi
for c in "4096 0" "4096 1" "8192 0" "8192 1"; do $B/bench_runtime $c 2>&1 | tee $L/bench_${c/ /_d}.log; done
for c in "4096 0" "8192 2"; do $B/bench_contract $c 2> $L/contract_${c/ /_d}.log | tee $L/contract_${c/ /_d}.csv | grep -E "cublas_emul|NativeCompat"; done
