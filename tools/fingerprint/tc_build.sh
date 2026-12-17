#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
cuda=/usr/local/cuda-13.4
"$cuda/bin/nvcc" -O3 -std=c++20 -gencode=arch=compute_120a,code=sm_120a -DRESIDUUM_BLOCK_SCALE -Ibenchmarks/micro -ftz=false -prec-div=true -prec-sqrt=true -fmad=false tools/fingerprint/tc_numerics.cu -o "$1"
