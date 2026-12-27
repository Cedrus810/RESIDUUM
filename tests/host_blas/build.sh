#!/usr/bin/env bash
# The host BLAS adapters and their test programs without CMake. Usage (repo root):
#   build.sh OUT [CUDA]     OUT already holds libresiduum.so
set -eo pipefail
O=${1:?out dir} C=${2:-/usr/local/cuda-13.4} S=src/interpose/host; p=()
F="-std=gnu++20 -O2 -Wall -Wextra -Iinclude -isystem $C/include"
g++ $F -fPIC -shared tests/host_blas/original.cpp -o "$O/liboriginal_blas.so"
for abi in lp64 ilp64; do
  D=(); [ $abi = lp64 ] || D=(-DRESIDUUM_ILP64)
  g++ $F "${D[@]}" -fPIC -shared -fvisibility=hidden $S/host_blas.cpp $S/host_tuning.cpp -Wl,--no-undefined -Wl,--version-script=$S/exports.map \
    -L"$O" -lresiduum -L"$C/lib64" -lcudart -ldl -Wl,-rpath,'$ORIGIN' -Wl,-rpath-link,"$C/lib64" -o "$O/libresiduum_blas_$abi.so" & p+=($!)
  g++ $F "${D[@]}" tests/host_blas/client.cpp -L"$O" -loriginal_blas -lpthread -Wl,-rpath,'$ORIGIN' -o "$O/host_client_$abi" & p+=($!)
done
for x in "${p[@]}"; do wait "$x"; done; echo "built $O"
