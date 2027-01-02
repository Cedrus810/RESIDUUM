#!/usr/bin/env bash
# gpu-host, repo root: the optimization list of 2026-12-23, new sources (build_opt) against the
# build that was measured before (build_zl, its sources in base/). Needs the GPU to itself for
# everything but build.
#   run.sh build     CPU only, a few minutes
#   run.sh test      correctness, about 5 minutes; "tests ok" at the end
#   run.sh compare   old and new in turn, 3 rounds; then the traversal groups and the host pipeline
C=/usr/local/cuda-13.4 N=build_opt B=build_zl D=experiments/2026-12-23_checklist; O=$D/out; mkdir -p $O logs_opt
export LD_LIBRARY_PATH=$C/lib64 OUT=$N PREV=$B
F="-O3 -std=c++20 -arch=sm_120 --expt-relaxed-constexpr --expt-extended-lambda"
busy() { nvidia-smi --query-compute-apps=pid,name --format=csv,noheader; }
free() { [ -z "$(busy)" ] || { echo "GPU in use: $(busy)"; exit 1; }; }
case $1 in
build)
  renice -n 19 $$ > /dev/null
  bash experiments/2026-12-23_zgemm/build.sh || exit 1
  # V1 for the shared library: kept if nothing it includes is newer
  mkdir -p $N/abi/pic; new=0
  for f in $(tr -d '\\' < logs_z/v1.deps); do [ -f "$f" ] && [ "$f" -nt $B/abi/pic/fused_v1.o ] && new=1; done
  [ $new = 1 ] || { cp $B/abi/pic/fused_v1.o $N/abi/pic/; touch $N/abi/pic/fused_v1.o; }
  bash experiments/2026-12-23_zgemm/build_abi.sh build || exit 1
  $C/bin/nvcc $F -Isrc -Iinclude -DPROBE_GROUP benchmarks/gemm/bench_versions.cu $N/obj/*.o -lcublas -lnvidia-ml -o $N/bench_versions & a=$!
  cp benchmarks/gemm/bench_versions.cu base/benchmarks/gemm/
  $C/bin/nvcc $F -Ibase/src -Ibase/include base/benchmarks/gemm/bench_versions.cu $B/obj/*.o -lcublas -lnvidia-ml -o $B/bench_versions & b=$!
  L=$(realpath "$(find -L build_proto/openblas -name 'lib*openblas*.so*' | head -1)")
  g++ -O2 -std=gnu++20 -DCBLAS=scipy_cblas_dgemm benchmarks/host/breakeven.cpp "$L" -Wl,-rpath,"$(dirname "$L")" -o $N/breakeven || exit 1
  wait $a && wait $b && echo "build ok" ;;
test)
  # AQMR has the GPU between the re-timing and this (agreed 2026-12-23): until its script is
  # gone, finished or not, and the GPU is free.
  while pgrep -f run_check_explicit.sh > /dev/null || [ -n "$(busy)" ]; do sleep 10; done
  echo "$(date '+%F %T') GPU handed over"
  free
  { bash experiments/2026-12-23_zgemm/build.sh test; bash experiments/2026-12-23_zgemm/build.sh alone; bash experiments/2026-12-23_zgemm/build_abi.sh test; } | tee $O/test.txt
  grep -vE "rc=0|PASSED" $O/test.txt | grep -q . && { echo "tests FAILED"; exit 1; }
  echo "tests ok" ;;
compare)
  free
  for r in 1 2 3; do for v in $([ $((r % 2)) = 1 ] && echo $B $N || echo $N $B); do
    f=$O/${v}_$r.csv; [ -f $f ] && continue
    { for n in 2048 4096 8192; do $v/bench_versions dgemm $n $([ $n = 2048 ] || echo 30); done
      for n in 2048 4096; do $v/bench_versions zgemm $n $([ $n = 2048 ] || echo 30); done
      $v/bench_versions dgemm 16384 30 0; $v/bench_versions dgemm 16384 0 2
      for n in 16 32 64 128 256 512; do $v/bench_versions batched $n; done
      $v/bench_versions prepared 4096; } > $f.part 2>> $O/run.log && mv $f.part $f; echo "$(date +%T) $f"
  done; done
  for r in 1 2; do for g in 4 2 6 8 12 16; do for n in 4096 8192; do
    f=$O/group${g}_${n}_$r.csv; [ -f $f ] || PROBE_GROUP=$g $N/bench_versions dgemm $n 30 0 > $f 2>> $O/run.log; done; done; done; echo "$(date +%T) groups"
  export OPENBLAS_NUM_THREADS=24 LD_PRELOAD=$PWD/$N/abi/libresiduum_blas_lp64.so RESIDUUM_HOST=1 RESIDUUM_HOST_FORCE=1
  for n in 4096 8192; do for p in off 1:2048 2:2048 4:2048 8:2048 4:1024 4:4096; do
    f=$O/host_${n}_${p/:/x}.csv; [ -f $f ] || RESIDUUM_HOST_PIPELINE=${p/off/} $N/breakeven $n > $f 2>> $O/run.log; done; done
  unset LD_PRELOAD; echo "$(date +%T) host pipeline"
  python3 $D/table.py $O | tee $O/table.md ;;
*) sed -n 2,8p "$0"; exit 2 ;;
esac
