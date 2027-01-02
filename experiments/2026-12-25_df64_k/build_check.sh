#!/usr/bin/env bash
# Builds check_base and check_df64 on gpu-host. Run build.sh first. Then:
#   ./check_base write ref.bin 16 && ./check_df64 compare ref.bin 16      (16 atoms)
set -eo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); G=/path/to/gpu4pyscf_df64; N=/usr/local/cuda-13.4/bin/nvcc; O=$G/build_rys_df64_k2
nice $N -O3 -std=c++17 -arch=sm_120 -dc -I$G/gpu4pyscf/lib -c $HERE/check_k.cu -o $O/check_k.cu.o
B="$G/build_rys/rys_constant.cu.o $G/build_rys/rys_roots_dat.cu.o $O/check_k.cu.o"
nice $N -arch=sm_120 $B $G/build_rys/rys_contract_k.cu.o $G/build_rys/unrolled_rys_k.cu.o -o $HERE/check_base
nice $N -arch=sm_120 $B $O/unrolled_rys_k_df64.o $O/rys_contract_k_df64.o -o $HERE/check_df64
echo DONE
