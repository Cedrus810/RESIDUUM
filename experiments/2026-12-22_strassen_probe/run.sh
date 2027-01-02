#!/usr/bin/env bash
# On gpu-host, synced repo root: bash experiments/2026-12-22_strassen_probe/run.sh OBJ_DIR [N...]
set -eo pipefail
OBJ=${1:?object dir}; shift
export LD_LIBRARY_PATH=/usr/local/cuda-13.4/lib64
L=logs_strassen; mkdir -p $L build_probe
/usr/local/cuda-13.4/bin/nvcc -O3 -std=c++20 -arch=sm_120 --expt-relaxed-constexpr --expt-extended-lambda \
  -Isrc -Iinclude -Xptxas -v benchmarks/gemm/probe_strassen.cu "$OBJ"/{scan,encode,modgemm}.o \
  -o build_probe/probe_strassen > $L/build.log 2>&1 || { grep -m20 error $L/build.log; exit 1; }
grep -oE "[0-9]+ bytes spill stores|Used [0-9]+ registers" $L/build.log | paste -sd' '
others() { nvidia-smi --query-compute-apps=pid,name --format=csv,noheader | grep -v probe_strassen || true; }
for n in "${@:-8192}"; do
  : > $L/busy; ( while :; do others >> $L/busy; sleep 0.5; done ) & w=$!
  build_probe/probe_strassen "$n" 2>&1 | tee "$L/$n.log" || true
  kill $w; wait $w 2>/dev/null || true
  [ -s $L/busy ] && echo "  DISTURBED: $(sort -u $L/busy | head -3)" | tee -a "$L/$n.log"
done
true
