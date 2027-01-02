#!/usr/bin/env bash
# On gpu-host, repo root. `test`: correctness, may share the GPU. `bench N...`: every
# timing waits for a quiet GPU and is repeated if another process appeared.
set -o pipefail
B=${B:-build_zoom} L=${L:-logs_zoom}; export LD_LIBRARY_PATH=/usr/local/cuda-13.4/lib64; mkdir -p $L/bench
run() { local n=$1; shift; timeout 100 "$@" > $L/$n.log 2>&1; echo "$n rc=$? | $(tail -n1 $L/$n.log | cut -c1-120)"; }
if [ "$1" = test ]; then
  for t in test_v0 test_abook_m1 test_contract test_dgemm_shapes test_epilogue; do run $t $B/$t & done
  for t in test_contract test_fallback; do run memcheck_$t /usr/local/cuda-13.4/bin/compute-sanitizer --tool memcheck $B/$t --memcheck & done
  wait; run test_fallback $B/test_fallback; exit
fi
shift
for n in "$@"; do $B/bench_contract $n > $L/bench/$n.csv 2> $L/bench/$n.log; echo "bench $n rc=$?"; grep -E "cublas_emul|NativeCompat" $L/bench/$n.csv; done
