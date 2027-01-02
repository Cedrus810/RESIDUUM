#!/usr/bin/env bash
# gpu-host: waits until the GPU has been free for 30 s, with nobody's Python starting, then runs systems.py.
cd "$(dirname "$0")"; free=0
while [ $free -lt 10 ]; do
  if [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] || pgrep -f 'envs/[A-Za-z0-9_.-]*/bin/python' > /dev/null; then free=0; else free=$((free+1)); fi
  sleep 3
done
echo "=== $(date +%T) start"; ../venv/bin/python -u systems.py "$@" 2>&1 | grep --line-buffered -v -i warn; echo "=== $(date +%T) QUEUE DONE"
