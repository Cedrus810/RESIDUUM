#!/bin/bash
# Hardware counters of the heaviest launch of each integral kernel, on gpu-host (one program run per kernel).
#   ncu.sh            all kernels, --set full
#   SET="--section LaunchStats" OUT=dir ncu.sh    dry run
set -eo pipefail
export HOME=/path/to/home PYTHONDONTWRITEBYTECODE=1
cd /path/to/residuum
D=experiments/2026-12-24_track_n; OUT=${OUT:-$D/raw/ncu}; SET=${SET:---set full}
NCU=/usr/local/cuda-13.4/bin/ncu
E=/path/to/miniforge3/envs/pyscf-env; P=$E/lib/python3.12/site-packages
export LD_LIBRARY_PATH=$P/nvidia/cu13/lib:$P/cutensor/lib
mkdir -p "$OUT"
profile() {  # direct|df KERNEL SKIP MS
  local f=$OUT/$2.ncu-rep
  [ -s "$f" ] && { echo "have $f"; return 0; }
  echo "$(date +%T) $2 launch $3 ($4 ms in nsys)"
  timeout 900 $NCU $SET --clock-control boost -k "$2" -s "$3" -c 1 --kill yes -o "$f" \
    $E/bin/python -B $D/dft.py "$1" 16 def2-tzvpp > "$OUT/$2.log" 2>&1 || true   # --kill ends the program early
  [ -s "$f" ] || { echo "no report:"; tail -5 "$OUT/$2.log"; }
}
python3 $D/ncu_pick.py $D/raw/dft_direct.sqlite ${DIRECT-rys_k_kernel md_j_1dm_kernel rys_k_1000 rys_k_0000 md_j_2_1 rys_ejk_ip1_kernel} > "$OUT/direct.txt"
python3 $D/ncu_pick.py $D/raw/dft_df.sqlite ${DF-sum_ejk_int3c2e_ip1_kernel} > "$OUT/df.txt"
while read -r k s ms; do profile direct "$k" "$s" "$ms" < /dev/null; done < "$OUT/direct.txt"
while read -r k s ms; do profile df "$k" "$s" "$ms" < /dev/null; done < "$OUT/df.txt"
python3 $D/ncu_table.py "$OUT"/*.ncu-rep | tee "$OUT/table.txt"
