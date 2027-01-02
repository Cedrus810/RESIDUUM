#!/usr/bin/env bash
# On gpu-host (CPU only): libgvhf_rys_df64_kg.so, that is libgvhf_rys_df64_k2.so with the gradient kernels,
# and check_base / check_df64. build.sh [CLASS...]: classes that keep an unrolled kernel. Needs ../df64_k/build.sh to have run.
set -eo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); G=/path/to/gpu4pyscf_df64; L=$G/gpu4pyscf/lib; N=/usr/local/cuda-13.4/bin/nvcc
KEEP=("$@"); [ $# -gt 0 ] || KEEP=(0000 1000 1010 1100 1110 2000 2010 2020 2100 2200)
K=$HERE/../df64_k; O=$G/build_rys_df64_kg; mkdir -p $O
F="-O3 -std=c++17 -arch=sm_120 -dc -Xcompiler -fPIC,-fopenmp -I$K -I$L -I$L/gvhf-rys -I/path/to/residuum/include"
python3 $HERE/gen_ejk_ip1_df64.py $L/gvhf-rys/unrolled_ejk_ip1.cu "${KEEP[@]}" > $O/unrolled_ejk_ip1_df64.cu
python3 $HERE/gen_ejk_ip1_general_df64.py $L/gvhf-rys > $O/rys_contract_jk_ip1_df64.cu
P=()
for f in unrolled_ejk_ip1_df64 rys_contract_jk_ip1_df64; do
  nice $N $F -DRESIDUUM_USE_DF64 -Xptxas -v -c $O/$f.cu -o $O/$f.o > $O/$f.log 2>&1 & P+=($!)
done
nice $N $F -c $HERE/check_grad.cu -o $O/check_grad.o & P+=($!)
for p in "${P[@]}"; do wait $p || { echo FAILED; grep -h error -A3 $O/*.log | head -40; exit 1; }; done
REST=$(ls $G/build_rys_df64_all/*.o | grep -v "/unrolled_rys_k.cu.o\|/rys_contract_k.cu.o\|/unrolled_ejk_ip1.cu.o\|/rys_contract_jk_ip1.cu.o")
B=$(ls $G/build_rys/*.cu.o | grep -v "/unrolled_ejk_ip1.cu.o\|/rys_contract_jk_ip1.cu.o")
nice $N -arch=sm_120 -shared -Xcompiler -fPIC,-fopenmp $REST $G/build_rys_df64_k2/*_df64.o $O/*_df64.o -o $L/libgvhf_rys_df64_kg.so & P=($!)
nice $N -arch=sm_120 $O/check_grad.o $(ls $G/build_rys/*.cu.o) -o $HERE/check_base & P+=($!)
nice $N -arch=sm_120 $O/check_grad.o $B $O/*_df64.o -o $HERE/check_df64 & P+=($!)
for p in "${P[@]}"; do wait $p || { echo FAILED link; exit 1; }; done
echo "DONE $L/libgvhf_rys_df64_kg.so"
