#!/usr/bin/env bash
# Interposer and its test programs without CMake. Usage (repo root):
#   build.sh OUT [CUDA]     OUT already holds libresiduum.so
set -eo pipefail
O=${1:?out dir} C=${2:-/usr/local/cuda-13.4}
F="-std=c++20 -O2 -Wall -Wextra -Isrc -Iinclude -isystem $C/include"
g++ $F -fPIC -shared src/interpose/cublas/interpose.cpp src/interpose/cutensor/interpose.cpp src/dispatcher/planner/tuning.cpp -Wl,--version-script=src/interpose/cublas/exports.map -Wl,--no-undefined \
  -L"$O" -lresiduum -L"$C/lib64" -lcublas -lcudart -ldl -Wl,-rpath,'$ORIGIN' -Wl,-rpath-link,"$C/lib64" -o "$O/libresiduum_interpose.so" & p=($!)
g++ $F tests/interpose/client.cpp -L"$C/lib64" -lcublas -lcudart -lpthread -Wl,-rpath-link,"$C/lib64" -o "$O/client" & p+=($!)
g++ $F tests/interpose/client.cpp -L"$C/lib64" -lcublas_static -lcublasLt_static -lcudart_static -lculibos -lpthread -ldl -lrt -o "$O/client_static" & p+=($!)
for x in "${p[@]}"; do wait "$x"; done; echo "built $O"
