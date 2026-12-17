#!/usr/bin/env bash
# B1 rerun: only mem_read / mem_write / mem_copy, same protocol as measure.py.
set -eo pipefail
cd "$(dirname "$0")/../.."
out=experiments/2026-12-16_c0_mem_rerun
cuda=/usr/local/cuda-13.4
[[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]] || exit 3
{
 echo START
 "$cuda/bin/nvcc" -std=c++20 -O3 -gencode=arch=compute_120a,code=sm_120a -DRESIDUUM_BLOCK_SCALE -ftz=false -prec-div=true -prec-sqrt=true -fmad=false benchmarks/micro/roofline.cu -o "$out/micro"
 "$cuda/bin/cuobjdump" -sass "$out/micro" > "$out/sass.txt"
 "$out/micro" --check > "$out/check.out"
 grep -E "mem_" "$out/check.out"
 python3 -B - <<'PY'
import sys, csv
from pathlib import Path
sys.path.insert(0, 'benchmarks/micro')
import measure as m
out = Path('experiments/2026-12-16_c0_mem_rerun')
allowed = m.check_instructions(out)
rows = {}
for i in (19, 20, 21):
    m.idle()
    k = m.key(i, 0)
    print('START', k, flush=True)
    try:
        rows[k] = m.run_job(Path(out/'micro').resolve(), out, i, 0)
    except (RuntimeError, ValueError, OSError) as e:
        rows[k] = dict(mode=k[0], variant=k[1], status=f'rejected:{e}', c2=0)
    print('END', rows[k], flush=True)
    m.save(out, rows)
PY
 echo "END passed ${SECONDS}s"
} 2>&1 | awk '{print strftime("%FT%T%z"),$0;fflush()}' | tee -a "$out/run.log"
