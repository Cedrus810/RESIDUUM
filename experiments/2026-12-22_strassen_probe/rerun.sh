#!/usr/bin/env bash
# On gpu-host, repo root: bash .../rerun.sh PROGRAM SECONDS N...   (PROGRAM in build_probe/)
# Runs each size when no other compute process is on the GPU; a run that shared the
# GPU is thrown away and repeated. Gives up after WAIT seconds (default 3600).
set -o pipefail
export LD_LIBRARY_PATH=/usr/local/cuda-13.4/lib64
P=$1 SEC=$2; shift 2; L=logs_strassen; END=$((SECONDS + ${WAIT:-3600}))
others() { nvidia-smi --query-compute-apps=pid,name --format=csv,noheader | grep -v "$P"; }
for n in "$@"; do
  while :; do
    [ $SECONDS -lt $END ] || { echo "$P $n: no quiet GPU in time"; exit 1; }
    [ -z "$(others)" ] || { sleep 1; continue; }
    : > $L/busy.$P; ( while :; do others >> $L/busy.$P; sleep 0.25; done ) & w=$!
    build_probe/$P "$n" "$SEC" > $L/$P.$n.log 2>&1; rc=$?
    kill $w; wait $w 2>/dev/null; others >> $L/busy.$P
    [ -s $L/busy.$P ] || { echo "clean rc=$rc"; cat $L/$P.$n.log; break; }
    echo "$P $n: disturbed, again"; mv $L/$P.$n.log $L/$P.$n.disturbed
  done
done
