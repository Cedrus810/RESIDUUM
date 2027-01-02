#!/usr/bin/env bash
set -euo pipefail
: "${RESIDUUM_BUILD:?invoke via portable.sh}"
cuda=/usr/local/cuda-13.4
cmake --preset gpu-gpu-host -B "$RESIDUUM_BUILD" -DCMAKE_BUILD_TYPE=Release
cmake --build "$RESIDUUM_BUILD" --target residuum_fingerprint -j 2 -v
"$cuda/bin/nvcc" --version
nvidia-smi
python3 -B tools/fingerprint/fingerprint.py "$RESIDUUM_BUILD" "$cuda" "$1"
