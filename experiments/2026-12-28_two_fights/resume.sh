#!/usr/bin/env bash
# gpu-host, repo root: once the build is done, the regression, then run.sh.
E=experiments/2026-12-28_two_fights
while pgrep -f '2026-12-23_zgemm/build(_abi)?\.sh build' > /dev/null; do sleep 1; done
echo "$(date '+%F %T') regression"; OUT=build_nl bash experiments/2026-12-23_zgemm/build.sh test
LD_LIBRARY_PATH=/usr/local/cuda-13.4/lib64 timeout 100 build_nl/abi/test_api > logs_nl/test_api.log 2>&1; echo "test_api rc=$? $(tail -n 1 logs_nl/test_api.log)"
exec bash $E/run.sh
