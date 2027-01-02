#!/usr/bin/env bash
# gpu-host, repo root: shared library, interposer and host adapter with ZGEMM, then their tests.
# build_abi.sh build | test
C=/usr/local/cuda-13.4 O=${OUT:-build_zl}; L=logs_${O#build_}; mkdir -p $L; renice -n 19 $$ > /dev/null
[ "$1" = test ] || {
{ bash experiments/2026-12-22_m2_task21_abi/build.sh $O/abi && bash tests/interpose/build.sh $O/abi $C && bash tests/host_blas/build.sh $O/abi $C; } > $L/build_abi.log 2>&1 || { tail -n 5 $L/build_abi.log; exit 1; }
grep exports $L/build_abi.log; exit; }
export LD_LIBRARY_PATH=$C/lib64
( timeout 100 $O/abi/test_api > $L/test_api.log 2>&1; echo "test_api rc=$? $(tail -n 1 $L/test_api.log)" ) &
( timeout 100 bash tests/interpose/test.sh $O/abi emulated 2>&1 | tail -n 1 ) &
( timeout 100 bash tests/host_blas/test.sh $O/abi gpu 2>&1 | tail -n 1 ) & wait
