#!/usr/bin/env bash
# gpu-host, repo root: build_proto = build_prod plus the sources changed on 2026-12-23.
#   build.sh          then: build.sh test
set -o pipefail
C=/usr/local/cuda-13.4 O=build_proto PREV=build_prod L=logs_proto; export LD_LIBRARY_PATH=$C/lib64; mkdir -p $O/abi $L
F="-O3 -std=c++20 -arch=sm_120 --expt-relaxed-constexpr --expt-extended-lambda -Isrc -Iinclude -Itests -Ithird_party/cutlass/include"
if [ "$1" != test ]; then
  cp -rp $PREV/obj $O/; cp -rp $PREV/abi/pic $O/abi/
  $C/bin/nvcc $F -c src/blas/batched/dgemm_batched.cu -o $O/obj/dgemm_batched.o || exit 1
  bash benchmarks/run_protocol.sh build $O > $L/build.log 2>&1 & a=$!
  $C/bin/nvcc $F tests/gpu/test_batched.cu $O/obj/*.o -lcublas -o $O/test_batched & b=$!
  { bash experiments/2026-12-22_m2_task21_abi/build.sh $O/abi && bash tests/interpose/build.sh $O/abi $C; } > $L/build_abi.log 2>&1 & c=$!
  rc=0; wait $a || rc=1; wait $b || rc=1; wait $c || rc=1
  tail -qn 1 $L/build.log $L/build_abi.log; echo "build rc=$rc"; exit $rc
fi
( $O/abi/test_api > $L/test_api.log 2>&1; echo "test_api rc=$? $(tail -n 1 $L/test_api.log)" ) &
( $O/test_batched > $L/test_batched.log 2>&1; echo "test_batched rc=$? $(tail -n 1 $L/test_batched.log)" ) &
( bash tests/interpose/test.sh $O/abi emulated 2>&1 | grep -v 'On entry' | tee $L/interpose.log | tail -n 8; echo "interpose rc=${PIPESTATUS[0]}" ) &
wait
