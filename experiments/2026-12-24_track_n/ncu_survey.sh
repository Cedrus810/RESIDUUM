#!/bin/bash
# Load of the SMs over many launches of the integral kernels, four metrics each; on gpu-host, as root.
set -eo pipefail
export HOME=/path/to/home PYTHONDONTWRITEBYTECODE=1
cd /path/to/residuum
D=experiments/2026-12-24_track_n; OUT=$D/raw/ncu_survey
NCU=/usr/local/cuda-13.4/bin/ncu
M=gpu__time_duration.sum,sm__cycles_elapsed.max,sm__cycles_active.avg,sm__pipe_fp64_cycles_active.avg.pct_of_peak_sustained_elapsed,sm__pipe_fp64_cycles_active.avg.pct_of_peak_sustained_active
E=/path/to/miniforge3/envs/pyscf-env; P=$E/lib/python3.12/site-packages
export LD_LIBRARY_PATH=$P/nvidia/cu13/lib:$P/cutensor/lib
[ "$1" = list ] && exec $NCU --metrics $M --list-metrics
mkdir -p "$OUT"
survey() {  # TAG direct|df REGEX LAUNCHES
  local f=$OUT/$1.ncu-rep
  [ -s "$f" ] && { echo "have $f"; return 0; }
  echo "$(date +%T) $1: first $4 launches of $3"
  timeout 900 $NCU --metrics $M --clock-control boost -k "regex:$3" -c "$4" --kill yes -o "$f" \
    $E/bin/python -B $D/dft.py "$2" 16 def2-tzvpp > "$OUT/$1.log" 2>&1 < /dev/null || true   # --kill ends the program early
  [ -s "$f" ] || { echo "no report:"; tail -5 "$OUT/$1.log"; }
}
survey scf direct '^(rys_k|md_j)' 3000
survey gradient direct '^rys_ejk_ip1_kernel$' 308
survey df_gradient df '^sum_ejk_int3c2e_ip1_kernel$' 10
python3 $D/ncu_survey.py "$OUT"/*.ncu-rep | tee "$OUT/table.txt"
