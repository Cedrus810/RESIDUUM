#!/usr/bin/env bash
# gpu-host: how much of the speedup is the smaller tasks. Upstream's double kernels with split_tasks.py against df64 with it.
# Every step waits for a free GPU. Finished steps are skipped, so it can be started again.
cd "$(dirname "$0")"
step() { local log=$1; shift; grep -qs "=== .* END" $log || bash run.sh "$@" > $log 2>&1; }
step native_probe_16.log probe.py 16 def2-tzvpp n0:0:0:0:0:0 n16:4:8:16:2:2 n16:2:4:16:1:1 n16:8:16:16:4:4 16:4:8:16:2:2
bash check.sh run native > native_check.log 2>&1
step native_probe_mixed.log probe.py mixed - n16:4:8:16:2:2 n16:2:4:16:1:1 n16:8:16:16:4:4 16:4:8:16:2:2
step native_bench.log ../df64_k/bench.py 16 def2-tzvpp base_p base_p base_p df64_p df64_p
step native_systems.log ../2026-12-25_df64_systems/systems.py h2o4_qz mixed h2o8_aug base_p,df64_p
step native_ferrocene.log ../2026-12-25_df64_systems/systems.py ferrocene base_p,df64_p
echo "ALL FINISHED $(date +%T)"
