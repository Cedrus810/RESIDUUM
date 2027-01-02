#!/usr/bin/env bash
# gpu-host: the same wait as queue.sh, then same_density_grad.py.
cd "$(dirname "$0")"; free=0
while [ $free -lt 10 ]; do
  if [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] || pgrep -f 'envs/[A-Za-z0-9_.-]*/bin/python' > /dev/null; then free=0; else free=$((free+1)); fi
  sleep 3
done
echo "=== $(date +%T) start"; ../venv/bin/python -u same_density_grad.py "$@" 2>&1 | grep --line-buffered -v -i warn; echo "=== $(date +%T) END"
