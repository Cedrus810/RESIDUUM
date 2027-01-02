#!/usr/bin/env bash
# gpu-host, from the synced project root: run.sh BUILDDIR RAWNAME [MESH:MODES ...]. Waits for an idle card, checks, measures.
set -eo pipefail
cd "$(dirname "$0")/../.."
here=experiments/2026-12-28_hartley_fold; build=${1:?build directory}; raw=$here/${2:?raw name}; mkdir -p "$raw"
cases=("${@:3}"); [[ ${#cases[@]} -gt 0 ]] || cases=(96:40 128:59 192:79)
exec > >(tee -a "$raw/run.log") 2>&1
export LD_LIBRARY_PATH=/usr/local/cuda-13.4/lib64
nice bash $here/build.sh sm_120 "$build" /usr/local/cuda-13.4 "${cases[@]}"
cp "$build"/build*.log "$raw/"
free=0
while [ $free -lt 10 ]; do
  if [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] || pgrep -f 'envs/[A-Za-z0-9_.-]*/bin/python' > /dev/null; then free=0; else free=$((free+1)); fi
  sleep 3
done
echo "$(date '+%F %T') start"
nvidia-smi --query-gpu=name,driver_version,power.limit --format=csv,noheader
nvidia-smi --query-gpu=timestamp,clocks.sm,power.draw,temperature.gpu --format=csv,noheader,nounits -lms 200 > "$raw/smi.csv" & smi=$!
trap 'kill $smi' EXIT
for c in "${cases[@]}"; do n=${c%:*}; timeout 60 "$build/hartley$n"; timeout 90 "$build/hartley$n" --measure > "$raw/$n.csv"; done
echo "$(date '+%F %T') end"
python3 -I $here/table.py "$raw"/[0-9]*.csv | tee "$raw/table.md"
