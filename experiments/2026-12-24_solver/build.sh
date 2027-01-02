#!/usr/bin/env bash
# gpu-host, repo root: build.sh [BUILD]
set -eo pipefail
C=/usr/local/cuda-13.4 G=third_party/GEMMul8 B=${1:-build_opt}
nice -n 19 $C/bin/nvcc -O3 -std=c++20 -arch=sm_120 --expt-relaxed-constexpr --expt-extended-lambda -Isrc -Iinclude -I$G/include \
  experiments/2026-12-24_solver/solver.cu $B/obj/*.o $G/lib/libgemmul8.a -L$C/lib64 -lcublas -lcublasLt -lcusolver -lcuda -ldl -o $B/solver
echo built
