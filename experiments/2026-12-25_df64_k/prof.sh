#!/usr/bin/env bash
# gpu-host: prof.sh LABEL. Waits until the GPU has been free for 30 s, with nobody's Python starting, then profiles
# bench.py's library LABEL: two runs, the second is reported.
cd "$(dirname "$0")"; mkdir -p raw; free=0; L=$1
while [ $free -lt 10 ]; do
  if [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] || pgrep -f 'envs/[A-Za-z0-9_.-]*/bin/python' > /dev/null; then free=0; else free=$((free+1)); fi
  sleep 3
done
echo "=== $(date +%T) start $L"
nsys profile -t cuda --sample=none --cpuctxsw=none --force-overwrite=true --export=sqlite -o raw/$L \
  ../venv/bin/python -u bench.py 16 def2-tzvpp $L $L > raw/$L.log 2>&1
grep -E "E=|rror" raw/$L.log
S=$(grep "E=" raw/$L.log | tail -1 | grep -oP "SCF=\K[0-9.]+"); G=$(grep "E=" raw/$L.log | tail -1 | grep -oP "grad=\K[0-9.]+")
python3 families.py raw/$L.sqlite $G $S
python3 kernels.py raw/$L.sqlite $G $S
echo "=== $(date +%T) PROF DONE"
