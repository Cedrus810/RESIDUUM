#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
pids=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)
[[ -z "$pids" ]] || exit 3
tmp=$(mktemp -d /tmp/residuum-tc.XXXXXXXX)
trap 'rm -rf -- "$tmp"' EXIT
out=experiments/$(date +%F_tc_dense_fulda_%H%M%S)
mkdir "$out"
echo "$out"
{
 echo START
 nvidia-smi --query-gpu=name,driver_version,pci.bus_id,memory.free --format=csv
 /usr/local/cuda-13.4/bin/nvcc --version
 bash -x tools/fingerprint/tc_build.sh "$tmp/probe"
 python3 -B tools/fingerprint/tc_dense.py "$tmp/probe" "$out"
 echo "END passed ${SECONDS}s"
} 2>&1 | awk '{print strftime("%FT%T%z"),$0;fflush()}' | tee "$out/run.log"
