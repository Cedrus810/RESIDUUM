#!/usr/bin/env bash
# On gpu-host (CPU only): libgvhf_md_{base,df64}.so from source, and check_base / check_df64.
# build.sh [MAXNREG]: register limit of the df64 kernels, default 128 like upstream, or none.
set -eo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); G=/path/to/gpu4pyscf_df64; L=$G/gpu4pyscf/lib; N=/usr/local/cuda-13.4/bin/nvcc
R=${1:-128}; B=$G/build_md; O=$G/build_md_df64_$R; mkdir -p $B $O
F="-O3 -std=c++17 -arch=sm_120 -dc -Xcompiler -fPIC,-fopenmp -I$L -I$HERE -I/path/to/residuum/include"
for f in md_contract_j unrolled_md_j unrolled_md_j_4dm md_indices md_j_driver contract_int3c2e pbc_md_contract_j contract_Et; do
  [ -f $B/$f.o ] || { nice $N $F -c $L/gvhf-md/$f.cu -o $B/$f.o > $B/$f.log 2>&1 || { echo "FAILED $f"; grep error $B/$f.log | head; } & }
done
[ -f $B/md_pairdata.o ] || nice gcc -O3 -std=gnu99 -fPIC -fopenmp -I$L -c $L/gvhf-md/md_pairdata.c -o $B/md_pairdata.o &
nice $N $F -c $HERE/check_j.cu -o $O/check_j.o &
for j in 12 23; do python3 $HERE/gen_boys_table.py $j > $HERE/boys_table_$j.inc; done
python3 $HERE/gen_md_j_df64.py $L/gvhf-md/unrolled_md_j.cu $R > $O/unrolled_md_j_df64.cu
python3 $HERE/gen_md_general_df64.py $L/gvhf-md/md_contract_j.cu > $O/md_contract_j_df64.cu
rm -f $O/unrolled_md_j_df64.o $O/md_contract_j_df64.o
for f in unrolled_md_j_df64 md_contract_j_df64; do
  nice $N $F -Xptxas -v -c $O/$f.cu -o $O/$f.o > $O/$f.log 2>&1 || { echo "FAILED $f"; grep error -A3 $O/$f.log | head -40; } &
done
wait
[ -f $O/unrolled_md_j_df64.o ] && [ -f $O/md_contract_j_df64.o ] && [ $(ls $B/*.o | wc -l) -eq 9 ]
A=$(ls $B/*.o | grep -v "/unrolled_md_j.o\|/md_contract_j.o"); C="$B/unrolled_md_j_4dm.o $B/md_indices.o $B/md_j_driver.o $O/check_j.o"
nice $N -arch=sm_120 -shared -Xcompiler -fPIC,-fopenmp $B/*.o -o $L/libgvhf_md_base.so &
nice $N -arch=sm_120 -shared -Xcompiler -fPIC,-fopenmp $A $O/unrolled_md_j_df64.o $O/md_contract_j_df64.o -o $L/libgvhf_md_df64_$R.so &
nice $N -arch=sm_120 $C $B/unrolled_md_j.o $B/md_contract_j.o -o $HERE/check_base & nice $N -arch=sm_120 $C $O/unrolled_md_j_df64.o $O/md_contract_j_df64.o -o $HERE/check_df64_$R & wait
echo "DONE $L/libgvhf_md_df64_$R.so"
