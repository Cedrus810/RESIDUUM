#!/usr/bin/env bash
# Builds gpu4pyscf/lib/libgvhf_rys_df64_<tag>.so. Every object is rebuilt: headers are not tracked.
#   build_rys_df64.sh all    every file with RESIDUUM_USE_DF64
#   build_rys_df64.sh five   only the general and unrolled J/K kernels and rys_ejk_ip1_kernel
set -eo pipefail
cd /path/to/gpu4pyscf_df64
TAG=$1; NVCC=/usr/local/cuda-13.4/bin/nvcc; DIR=gpu4pyscf/lib/gvhf-rys; OUT=build_rys_df64_$TAG
FIVE=" rys_contract_jk rys_contract_k rys_contract_jk_ip1 unrolled_rys_jk unrolled_rys_k "
mkdir -p $OUT; rm -f $OUT/*.o
for o in build_rys/*.o; do
  f=$(basename $o .o)
  if [[ $f == *.c ]] || { [[ $TAG == five ]] && [[ $FIVE != *" ${f%.cu} "* ]]; }; then cp $o $OUT/; continue; fi
  while [ $(jobs -rp | wc -l) -ge 16 ]; do sleep 0.1; done
  nice $NVCC -O3 -std=c++17 -arch=sm_120 -dc -DRESIDUUM_USE_DF64 -Xcompiler -fPIC,-fopenmp \
    -Igpu4pyscf/lib -I/path/to/residuum/include -c $DIR/$f -o $OUT/$f.o &
done
wait
[ $(ls $OUT/*.o | wc -l) -eq $(ls build_rys/*.o | wc -l) ]
nice $NVCC -arch=sm_120 -shared -Xcompiler -fPIC,-fopenmp $OUT/*.o -o gpu4pyscf/lib/libgvhf_rys_df64_$TAG.so
echo "DONE gpu4pyscf/lib/libgvhf_rys_df64_$TAG.so"
