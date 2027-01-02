#!/usr/bin/env bash
# gpu-host, from the synced project root: run.sh BUILDDIR RAWNAME [extra args...]
# Waits for an idle card (30s continuous), checks correctness, runs D2 budget sweep.
set -eo pipefail
cd "$(dirname "$0")/../.."
build=${1:?build directory}; raw=experiments/2026-12-28_fp32_d2/${2:?raw name}; shift 2
mkdir -p "$raw"
exec > >(tee -a "$raw/run.log") 2>&1
export LD_LIBRARY_PATH=/usr/local/cuda-13.4/lib64
nice bash experiments/2026-12-28_fp32_d2/build.sh sm120 "$build" /usr/local/cuda-13.4 > "$raw/build.log" 2>&1

free=0
while [ $free -lt 10 ]; do
  if [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] || pgrep -f 'envs/[A-Za-z0-9_.-]*/bin/python' > /dev/null; then
    free=0
  else
    free=$((free + 1))
  fi
  sleep 3
done

echo "$(date '+%F %T') start"
nvidia-smi --query-gpu=name,driver_version,power.limit --format=csv,noheader
"$build/fp32_budget120" --check > "$raw/check.log"
cat "$raw/check.log"

nvidia-smi --query-gpu=timestamp,clocks.sm,power.draw,temperature.gpu,utilization.gpu \
  --format=csv,noheader,nounits -lms 200 > "$raw/smi.csv" & smi=$!
trap 'kill $smi' EXIT

"$build/fp32_budget120" "$@" > "$raw/budget.csv"
echo "$(date '+%F %T') end"
