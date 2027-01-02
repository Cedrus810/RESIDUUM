#!/usr/bin/env bash
# On gpu-host, from the synced repo root: bash benchmarks/gemm/run_probe.sh LOG SECONDS [FILTER] [N...]
# Needs the objects of an earlier build in build_t19/obj.
set -eo pipefail
LOG=$1 SEC=$2 FILTER=${3:-}; shift 3 || true
mkdir -p build_probe logs_probe
/usr/local/cuda-13.4/bin/nvcc -O3 -std=c++20 -arch=sm_120 --expt-relaxed-constexpr --expt-extended-lambda \
  -Isrc -Iinclude -Ithird_party/cutlass/include -Xptxas -v benchmarks/gemm/probe_modgemm.cu \
  build_t19/obj/{scan,encode,modgemm}.o -lnvidia-ml -lcuda -o build_probe/probe > "logs_probe/$LOG.build.log" 2>&1 \
  || { grep -m20 error "logs_probe/$LOG.build.log"; exit 1; }
awk '/Compiling entry function/{k=$0} /spill stores/{sp=$0} /Used [0-9]+ registers/{if(k~/probe_kernel|tma_kernel/){match(k,/(probe|tma)[a-z_]*I[A-Za-z0-9]*E/); n=substr(k,RSTART,RLENGTH); match($0,/Used [0-9]+/); r=substr($0,RSTART,RLENGTH); match(sp,/[0-9]+ bytes spill stores/); print n, r, "regs,", substr(sp,RSTART,RLENGTH)}}' "logs_probe/$LOG.build.log"
for n in "${@:-8192}"; do build_probe/probe "$n" "$SEC" "$FILTER"; done 2>&1 | tee "logs_probe/$LOG.log"
