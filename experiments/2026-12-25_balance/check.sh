#!/usr/bin/env bash
# gpu-host: check.sh link: the class-by-class checks of K, gradient and J with this directory's kernels (CPU only).
#        check.sh run: compares them with upstream's kernels in double (GPU).
# With native as the second argument: upstream's kernels with smaller tasks.
set -eo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); G=/path/to/gpu4pyscf_df64; N=/usr/local/cuda-13.4/bin/nvcc; O=$G/build_prims; B=$G/build_rys; S=_df64; X=
if [ "$2" = native ]; then O=$G/build_prims_native; S=; X=_native; fi
if [ "$1" = link ]; then
  P=()
  nice $N -arch=sm_120 $B/rys_constant.cu.o $B/rys_roots_dat.cu.o $G/build_rys_df64_k2/check_k.cu.o $O/{unrolled_rys_k,rys_contract_k}$S.o -o $HERE/check_k$X & P+=($!)
  nice $N -arch=sm_120 $G/build_rys_df64_kg/check_grad.o $(ls $B/*.cu.o | grep -v "/unrolled_ejk_ip1.cu.o\|/rys_contract_jk_ip1.cu.o") $O/{unrolled_ejk_ip1,rys_contract_jk_ip1}$S.o -o $HERE/check_grad$X & P+=($!)
  nice $N -arch=sm_120 $G/build_md/{unrolled_md_j_4dm,md_indices,md_j_driver}.o $G/build_md_df64_128/check_j.o $O/{unrolled_md_j,md_contract_j}$S.o -o $HERE/check_j$X & P+=($!)
  for p in "${P[@]}"; do wait $p || { echo FAILED link; exit 1; }; done
  echo LINKED; exit
fi
cd $HERE
for c in "k $G/df64_k" "grad $G/2026-12-25_df64_grad" "j $G/2026-12-25_df64_j"; do
  set -- $c; echo "== $1"; $2/check_base write ref_$1.bin 16; ./check_$1$X compare ref_$1.bin 16 > check_$1$X.log; tail -4 check_$1$X.log
done
echo CHECKS DONE
