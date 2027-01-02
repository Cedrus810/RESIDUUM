#!/usr/bin/env bash
# gpu-host, repo root. Build and run P1 breakdown + 2D CTA scheduling sweep on RTX 5090.
# Waits for 30s idle GPU with no envs/*/bin/python before executing GPU code.
set -euo pipefail
C=/usr/local/cuda-13.4
G=third_party/GEMMul8
B=build_p1
D=experiments/2027-01-01_dgemm_p1
mkdir -p "$B/obj" "$B/abi/pic" "$D/raw"

wait_idle() {
  local free=0
  while [ $free -lt 10 ]; do
    if [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] || pgrep -f 'envs/[A-Za-z0-9_.-]*/bin/python' > /dev/null; then
      free=0
    else
      free=$((free + 1))
    fi
    sleep 3
  done
}

case ${1:?build|run|test_p0} in
build)
  # Reuse unmodified build_fix objects where possible, recompile modified files with nice
  cp -an build_fix/obj/. "$B/obj/" 2>/dev/null || true
  cp -an build_fix/abi/. "$B/abi/" 2>/dev/null || true
  F="-O3 -std=c++20 -arch=sm_120 --expt-relaxed-constexpr --expt-extended-lambda -Isrc -Iinclude -Ithird_party/cutlass/include"
  nice -n 10 "$C/bin/nvcc" $F -c src/kernels/sm120/int8_gemm/modgemm.cu -o "$B/obj/modgemm.o"
  nice -n 10 "$C/bin/nvcc" $F -c src/dispatcher/features/scan_stats.cu -o "$B/obj/scan_stats.o"
  nice -n 10 "$C/bin/nvcc" $F -c src/blas/gemm/dgemm.cu -o "$B/obj/dgemm.o"
  nice -n 10 "$C/bin/nvcc" $F -I$G/include "$D/bench_p1.cu" "$B"/obj/*.o "$G/lib/libgemmul8.a" \
    -L"$C/lib64" -lcublas -lcublasLt -lcuda -lnvidia-ml -ldl -o "$B/bench_p1"
  echo "BUILT $B/bench_p1"
  ;;
run)
  wait_idle
  export LD_LIBRARY_PATH="$C/lib64"
  rm -f "$D/raw/e2e.csv" "$D/raw/stages.csv" "$D/raw/gpu.csv"
  (while :; do
    echo "$(date +%s.%N),$(nvidia-smi --query-gpu=clocks.sm,power.draw,temperature.gpu,memory.used --format=csv,noheader,nounits | tr -d ' ')"
    sleep 1
  done >> "$D/raw/gpu.csv") &
  W=$!
  trap 'kill $W 2>/dev/null || true' EXIT
  for n in 2048 4096 8192; do
    for p in 0 1 2; do
      echo "== $(date '+%F %T') N=$n proc=$p =="
      "$B/bench_p1" "$D/raw/e2e.csv" "$D/raw/stages.csv" "$n" "$p"
    done
  done
  echo "DONE P1"
  ;;
esac
