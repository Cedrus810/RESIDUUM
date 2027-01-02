#!/usr/bin/env bash
# gpu-host, repo root: run.sh build | test | bench RAW [rounds]
set -eo pipefail
D=experiments/2026-12-29_fp32_d3 C=/usr/local/cuda-13.4 O=build_d3; mkdir -p $O $D/raw; export LD_LIBRARY_PATH=$C/lib64
F="-O3 -std=c++20 -arch=sm_120 --expt-relaxed-constexpr --expt-extended-lambda -Isrc -Itests"
idle() { [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] || { echo "the GPU is in use"; exit 1; }; }
case ${1:?step} in
build) nice $C/bin/nvcc $F -Xptxas=-v tests/gpu/test_fp32_slices.cu -o $O/test_fp32 > $D/raw/build_test.log 2>&1 & a=$!
  nice $C/bin/nvcc $F benchmarks/gemm/bench_fp32.cu src/blas/sgemm/sgemm.cu -lcublas -o $O/bench_fp32 > $D/raw/build_bench.log 2>&1 & b=$!
  nice $C/bin/nvcc $F tests/gpu/test_sgemm.cu src/blas/sgemm/sgemm.cu -lcublas -o $O/test_sgemm > $D/raw/build_sgemm.log 2>&1 & c=$!
  wait $a; wait $b; wait $c; grep -A2 gemm_kernel $D/raw/build_test.log ;;
test) idle; timeout 100 $O/test_fp32 2>&1 | tee $D/raw/test.log
  timeout 100 $O/test_sgemm 2>&1 | tee $D/raw/test_sgemm.log
  for t in test_fp32 test_sgemm; do timeout 100 $C/bin/compute-sanitizer --tool memcheck $O/$t --memcheck 2>&1 | tee $D/raw/memcheck_$t.log | tail -n 2; done ;;
alone) idle; timeout 60 $O/test_sgemm alone 2>&1 | tee $D/raw/alone.log ;; # fills the memory
bench) R=$D/${2:?raw name}; mkdir -p "$R"; idle
  nvidia-smi --query-gpu=clocks.sm,power.draw,temperature.gpu --format=csv,noheader,nounits -lms 200 > "$R/smi.csv" & w=$!; trap 'kill $w' EXIT
  date '+%F %T start' >> "$R/run.log"; nvidia-smi --query-gpu=name,driver_version --format=csv,noheader >> "$R/run.log"
  for q in 0 1 2; do [ -f "$R/p$q.csv" ] || { $O/bench_fp32 ${SHAPES:-$D/shapes.csv} $q ${3:-} > "$R/p$q.tmp" 2>> "$R/run.log" && mv "$R/p$q.tmp" "$R/p$q.csv"; }; done
  date '+%F %T end' >> "$R/run.log" ;;
esac
