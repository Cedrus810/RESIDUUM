#!/usr/bin/env bash
# On gpu-host, repo root: tests, memcheck and benchmark of the outlier split.
# Waits for an idle GPU; a benchmark size is accepted only if no other compute
# process was present before, during (polled) or after it, and is retried otherwise.
set -o pipefail
B=build_split L=logs_split N=/usr/local/cuda-13.4/bin; export LD_LIBRARY_PATH=/usr/local/cuda-13.4/lib64
mkdir -p $L/bench
others() { nvidia-smi --query-compute-apps=pid,name --format=csv,noheader | grep -v "$B/"; } # names may be relative
idle() { local c=0; while [ $c -lt 3 ]; do [ -z "$(others)" ] && c=$((c+1)) || c=0; sleep 3; done; }
run() { local n=$1; shift; timeout 100 "$@" > $L/$n.log 2>&1; echo "$n rc=$? | $(tail -n1 $L/$n.log | cut -c1-100)"; }
if [ "$1" != bench ]; then idle
for t in test_contract test_modgemm_tma test_modgemm test_v0 test_dgemm_shapes test_epilogue; do run $t $B/$t & done
for t in test_contract test_modgemm_tma test_fallback; do run memcheck_$t $N/compute-sanitizer --tool memcheck $B/$t --memcheck & done
wait; run test_fallback $B/test_fallback; grep -E 'split' $L/test_contract.log; fi
for n in 2048 4096 8192; do
  for try in 1 2 3 4 5 6; do
    idle; : > $L/bench/busy
    ( while :; do others >> $L/bench/busy; sleep 0.5; done ) & w=$!
    $B/bench_contract $n > $L/bench/$n.csv 2> $L/bench/$n.log; kill $w; wait $w 2>/dev/null; others >> $L/bench/busy
    [ -s $L/bench/busy ] || { echo "bench $n clean (try $try)"; break; }
    echo "bench $n disturbed (try $try)"; mv $L/bench/$n.csv $L/bench/$n.disturbed
  done
done
grep -hE 'cublas_emul|NativeCompat' $L/bench/*.csv
