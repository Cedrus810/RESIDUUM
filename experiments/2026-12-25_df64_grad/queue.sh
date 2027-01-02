#!/usr/bin/env bash
# gpu-host: queue.sh PID...: waits for these to end and for the GPU to stay free for 30 s, with nobody's
# Python starting, then checks the gradient kernels class by class and runs the benchmark.
cd "$(dirname "$0")"; W=/path/to/gpu4pyscf_df64; free=0
busy() {
  for p in "$@"; do kill -0 $p 2>/dev/null && return 0; done
  [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] || pgrep -f 'envs/[A-Za-z0-9_.-]*/bin/python' > /dev/null
}
while [ $free -lt 10 ]; do if busy "$@"; then free=0; else free=$((free+1)); fi; sleep 3; done
echo "=== $(date +%T) start"
$W/chk/grad/base write ref.bin 16 && ./check_df64 compare ref.bin 16 > check_5090.log; tail -1 check_5090.log
grep -q "compared, 0 classes" check_5090.log || { echo "=== WRONG, no benchmark"; exit 1; }
$W/venv/bin/python -u $W/df64_k/bench.py 16 def2-tzvpp 2>&1 | grep --line-buffered -v -i warn
echo "=== $(date +%T) QUEUE DONE"
