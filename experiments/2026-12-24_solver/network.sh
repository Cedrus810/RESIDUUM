#!/usr/bin/env bash
# gpu-host, repo root, GPU alone: network.sh BUILD NETS. The networks of network.py with every
# method; NETS has NAME_N_KT_ORDER.txt. Resumes.
B=${1:-build_sk} NETS=${2:-nets} D=experiments/2026-12-24_solver/raw/network; mkdir -p $D; export LD_LIBRARY_PATH=/usr/local/cuda-13.4/lib64
export METHODS=native,residuum,residuum_one_scale,cublas_emulated,gemmul8_int8_15_fast,gemmul8_int8_17_fast,gemmul8_int8_20_fast,gemmul8_fp8_15_fast
[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] || { echo "GPU in use"; exit 1; }
while read -r x q; do
  [ -s $D/$x.csv ] && grep -q "^gemmul8_fp8_15" $D/$x.csv && continue
  CURVE=$D/curve_$x.csv $B/solver network $NETS/$x.txt $q > $D/$x.csv 2>&1; echo "$x rc=$? $(nvidia-smi --query-compute-apps=pid,name --format=csv,noheader)"
done <<< "lj38_2048_0.12_file 40
lj38_2048_0.10_file 46
lj38_2048_0.08_file 55
lj38_2048_0.06_file 60
lj38_4096_0.08_file 58
lj38_4096_0.06_file 60
chig_2048_0.5925_file 28
chig_4096_0.5925_file 31"
echo finished
