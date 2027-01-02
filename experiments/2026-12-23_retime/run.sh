#!/usr/bin/env bash
# gpu-host, repo root, GPU to itself: every timing of 2026-12-23 again, all with one build.
# Resumes: repeat the same command. No compiling on this machine meanwhile.
B=build_zl O=experiments/2026-12-23_retime/out; mkdir -p $O
say() { echo "$(date '+%F %T') $*"; }
[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] || { say "GPU in use, not started"; exit 1; }
[ -f $O/abi.ok ] || { say "library tests"; bash experiments/2026-12-23_zgemm/build_abi.sh test | tee $O/abi.txt; [ "$(grep -c PASSED $O/abi.txt)" = 3 ] && touch $O/abi.ok || { say "library tests failed"; exit 1; }; }
say "real matrices"; bash benchmarks/run_protocol.sh real $B $O/real logs_mid/L.bin; say "rc=$?"
say "host BLAS break-even"
[ -s $O/host/gpu.csv ] || OPENBLAS_NUM_THREADS=24 LD_LIBRARY_PATH=/usr/local/cuda-13.4/lib64 bash benchmarks/host/run.sh $B/abi $O/host "$(find -L build_proto/openblas -name 'lib*openblas*.so*' | head -1)" scipy_cblas_dgemm; say "rc=$?"
say "DGEMM"; bash benchmarks/run_protocol.sh synthetic $B $O/dgemm 2048 4096 8192; say "rc=$?"
say "ZGEMM"; bash benchmarks/run_protocol.sh complex $B $O/zgemm 2048 4096 8192; say "rc=$?"
say finished
