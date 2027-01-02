#!/usr/bin/env bash
# On gpu-host, repo root. `test`: every GPU test and memcheck subset, may share the GPU.
# `abi`: rebuild libresiduum.so and test it. `bench`: waits for a quiet GPU by itself.
set -o pipefail
B=build_batched L=logs_batched C=/usr/local/cuda-13.4; export LD_LIBRARY_PATH=$C/lib64; mkdir -p $L
run() { local n=$1; shift; timeout 100 "$@" > $L/$n.log 2>&1; echo "$n rc=$? | $(tail -n1 $L/$n.log | cut -c1-110)"; }
case $1 in
test)
  for t in test_batched test_modgemm test_modgemm_tma test_runtime test_contract test_dgemm_shapes test_epilogue test_v0 test_abook_m1; do run $t $B/$t & done; wait
  for t in test_batched test_contract test_runtime test_fallback test_modgemm_tma; do run memcheck_$t $C/bin/compute-sanitizer --tool memcheck $B/$t --memcheck & done; wait
  run test_fallback $B/test_fallback ;;
abi)
  bash experiments/2026-12-22_m2_task21_abi/build.sh build_abi > $L/abi_build.log 2>&1; tail -n 2 $L/abi_build.log
  run c_client build_abi/c_client; run test_api build_abi/test_api; run memcheck_test_api $C/bin/compute-sanitizer --tool memcheck build_abi/test_api ;;
bench) $B/bench_batched 2>&1 | tee $L/bench.log ;;
esac
