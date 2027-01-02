#!/usr/bin/env bash
# On gpu-host (CPU only): libgvhf_rys_df64_p.so and libgvhf_md_df64_p.so, the df64 libraries with split_tasks.py applied.
# build.sh native: libgvhf_rys_base_p.so and libgvhf_md_base_p.so, the same for upstream's double kernels.
# Needs the builds of ../df64_k, ../2026-12-25_df64_grad and ../2026-12-25_df64_j.
set -eo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); G=/path/to/gpu4pyscf_df64; L=$G/gpu4pyscf/lib; N=/usr/local/cuda-13.4/bin/nvcc
if [ "$1" = native ]; then
  O=$G/build_prims_native; S=; NAME=base_p; RYS=$G/build_rys; D=; mkdir -p $O; python3 $HERE/split_tasks.py $L native $O
else
  O=$G/build_prims; S=_df64; NAME=df64_p; RYS=$G/build_rys_df64_all; D=-DRESIDUUM_USE_DF64; mkdir -p $O
  python3 $HERE/split_tasks.py $L $G/build_rys_df64_k2 $G/build_rys_df64_kg $G/build_md_df64_128 $O
fi
F="-O3 -std=c++17 -arch=sm_120 -dc $D -Xptxas -v -Xcompiler -fPIC,-fopenmp -I$O -I$O/gvhf-rys -I$G/df64_k -I$G/2026-12-25_df64_j -I$L -I/path/to/residuum/include"
P=()
for f in {unrolled_rys_k,rys_contract_k,unrolled_ejk_ip1,rys_contract_jk_ip1,md_contract_j,unrolled_md_j}$S; do
  cmp -s $O/$f.cu $O/$f.done && continue  # compiled already
  { nice $N $F -c $O/$f.cu -o $O/$f.o > $O/$f.log 2>&1 && cp $O/$f.cu $O/$f.done; } & P+=($!)
done
for p in "${P[@]}"; do wait $p || { echo FAILED; grep -h error -A3 $O/*.log | head -40; exit 1; }; done
REST=$(ls $RYS/*.o | grep -v "/unrolled_rys_k.cu.o\|/rys_contract_k.cu.o\|/unrolled_ejk_ip1.cu.o\|/rys_contract_jk_ip1.cu.o")
MD=$(ls $G/build_md/*.o | grep -v "/unrolled_md_j.o\|/md_contract_j.o")
nice $N -arch=sm_120 -shared -Xcompiler -fPIC,-fopenmp $REST $O/{unrolled_rys_k,rys_contract_k,unrolled_ejk_ip1,rys_contract_jk_ip1}$S.o -o $L/libgvhf_rys_$NAME.so & P=($!)
nice $N -arch=sm_120 -shared -Xcompiler -fPIC,-fopenmp $MD $O/{unrolled_md_j,md_contract_j}$S.o -o $L/libgvhf_md_$NAME.so & P+=($!)
for p in "${P[@]}"; do wait $p || { echo FAILED link; exit 1; }; done
echo "DONE $(date +%T)"
