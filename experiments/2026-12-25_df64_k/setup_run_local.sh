#!/usr/bin/env bash
# gpu-host: a Python environment on the local disk (pyscf-env is on a slow NFS), then bench.py with it.
set -eo pipefail
cd "$(dirname "$0")"; V=/path/to/gpu4pyscf_df64/venv
if [ ! -f $V/READY ]; then
  /usr/bin/python3.12 -m venv $V
  $V/bin/pip install --no-cache-dir --prefer-binary numpy==2.5.3 pyscf==2.14.0 gpu4pyscf-cuda13x==1.8.1 gpu4pyscf-libxc-cuda13x==0.8.1 cupy-cuda13x
  touch $V/READY
fi
echo "=== $(date +%T) env ready"
$V/bin/python -u bench.py ${1:-16} ${2:-def2-tzvpp}
echo "=== $(date +%T) ALL DONE"
