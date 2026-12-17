#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
mode=${1:---check}
case "$mode" in
  --check) out=experiments/$(date +%F_c0_check_fulda_%H%M%S); mkdir "$out";;
  --measure) [[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]] || exit 3
             out=${2:?provide experiment directory}; mkdir -p "$out";;
  *) exit 2;;
esac
tmp=$(mktemp -d /tmp/residuum-micro.XXXXXXXX)
trap 'rm -rf -- "$tmp"' EXIT
echo "$out"
cuda=/usr/local/cuda-13.4
{
 echo START "$mode"
 nvidia-smi --query-gpu=name,driver_version,pci.bus_id,memory.free --format=csv
 "$cuda/bin/nvcc" --version
 "$cuda/bin/nvcc" -std=c++20 -O3 -gencode=arch=compute_120a,code=sm_120a -DRESIDUUM_BLOCK_SCALE -ftz=false -prec-div=true -prec-sqrt=true -fmad=false -Xptxas=-v benchmarks/micro/roofline.cu -o "$tmp/micro"
 "$cuda/bin/cuobjdump" -sass "$tmp/micro" > "$out/sass.txt"
 "$tmp/micro" --check
 python3 -B benchmarks/micro/measure.py --inspect "$out"
 if [[ "$mode" == --check ]]; then
   "$cuda/bin/compute-sanitizer" --tool memcheck --error-exitcode 99 --log-file "$out/memcheck.log" "$tmp/micro" --check
   grep 'ERROR SUMMARY: 0 errors' "$out/memcheck.log"
 else
   python3 -B benchmarks/micro/measure.py "$tmp/micro" "$out"
 fi
 echo "END passed ${SECONDS}s"
} 2>&1 | awk '{print strftime("%FT%T%z"),$0;fflush()}' | tee -a "$out/run.log"
