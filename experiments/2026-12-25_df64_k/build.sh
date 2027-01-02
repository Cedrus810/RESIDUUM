#!/usr/bin/env bash
# Builds libgvhf_rys_df64_k2.so on gpu-host: the "all" library with the K kernels made by gen_rys_k_df64.py.
# Needs build_rys_df64.sh all (experiments/2026-12-24_track_n) to have run.
set -eo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); G=/path/to/gpu4pyscf_df64; NVCC=/usr/local/cuda-13.4/bin/nvcc
OUT=$G/build_rys_df64_k2; mkdir -p $OUT
python3 $HERE/gen_taylor.py > $HERE/boys_taylor.inc
python3 $HERE/gen_rys_k_df64.py $G/gpu4pyscf/lib/gvhf-rys/unrolled_rys_k.cu > $OUT/unrolled_rys_k_df64.cu
python3 $HERE/gen_rys_k_general_df64.py $G/gpu4pyscf/lib/gvhf-rys/rys_contract_k.cu > $OUT/rys_contract_k_df64.cu
rm -f $OUT/*.o
for f in unrolled_rys_k_df64 rys_contract_k_df64; do
  nice $NVCC -O3 -std=c++17 -arch=sm_120 -dc -DRESIDUUM_USE_DF64 -Xptxas -v -Xcompiler -fPIC,-fopenmp \
    -I$HERE -I$G/gpu4pyscf/lib -I$G/gpu4pyscf/lib/gvhf-rys -I/path/to/residuum/include \
    -c $OUT/$f.cu -o $OUT/$f.o > $OUT/$f.log 2>&1 || { echo "FAILED $f"; grep error -A3 $OUT/$f.log | head -40; } &
done
wait
[ -f $OUT/unrolled_rys_k_df64.o ] && [ -f $OUT/rys_contract_k_df64.o ]
nice $NVCC -arch=sm_120 -shared -Xcompiler -fPIC,-fopenmp \
  $(ls $G/build_rys_df64_all/*.o | grep -v "/unrolled_rys_k.cu.o\|/rys_contract_k.cu.o") $OUT/*_df64.o -o $G/gpu4pyscf/lib/libgvhf_rys_df64_k2.so
echo "DONE $G/gpu4pyscf/lib/libgvhf_rys_df64_k2.so"
