#!/usr/bin/env bash
# gpu-host, repo root, GPU free: fewer launches in scan, split and the |A||B| bound. Baseline:
# build_enc. product.sh time (1-2 min) | test (1-2 min) | app (3-4 min, in the background).
set -o pipefail
C=/usr/local/cuda-13.4 O=build_prod B=build_enc L=logs_prod; export LD_LIBRARY_PATH=$C/lib64; mkdir -p $L
others() { echo "others: [$(nvidia-smi --query-compute-apps=pid,name --format=csv,noheader)] $(pgrep -af 'gmx mdrun')"; }
case $1 in
time)
  bash experiments/2026-12-22_mid_size/build.sh $O $B 2>&1 | grep -E "rror|built" || exit 1
  others
  for r in 1 2; do for v in $B $O; do echo "== $v"; $v/bench_loop logs_mid/L.bin | tee $L/loop_${v}_$r.log | grep -E "residuum|gemmul8 20|stages|checksum"; done; done
  others ;;
test)
  others; p=()
  for t in test_contract test_batched test_modgemm test_modgemm_tma test_runtime test_v0 test_abook_m1 test_dgemm_shapes test_epilogue test_matrix; do
    ( timeout 90 $O/$t > $L/$t.log 2>&1; echo "$t rc=$?" ) & p+=($!); done; wait "${p[@]}"
  $O/test_fallback > $L/test_fallback.log 2>&1; echo "test_fallback (alone) rc=$?"
  for t in test_contract test_batched test_runtime test_modgemm_tma; do
    ( timeout 100 $C/bin/compute-sanitizer --tool memcheck $O/$t --memcheck > $L/memcheck_$t.log 2>&1
      echo "memcheck $t rc=$? $(grep "ERROR SUMMARY" $L/memcheck_$t.log)" ) & done; wait ;;
app)
  mkdir -p $O/abi/pic; new=0
  while read -r f; do [ "$f" -nt build_m3/abi/pic/fused_v1.o ] && new=1; done < build_mid/v1.deps
  [ $new = 0 ] && cp build_m3/abi/pic/fused_v1.o $O/abi/pic/ # V1 takes minutes to compile
  ( bash experiments/2026-12-22_m2_task21_abi/build.sh $O/abi && bash tests/interpose/build.sh $O/abi $C ) 2>&1 | grep -E "rror|built"
  for t in c_client test_api; do $O/abi/$t > $L/$t.log 2>&1; echo "$t rc=$?"; done
  bash tests/interpose/test.sh $O/abi emulated 2>&1 | tail -1
  sed "s/O=build_m3 OLD=build_t23 L=logs_m3/O=$O OLD=$B L=$L/" experiments/2026-12-22_m3_interpose/gpu-host.sh > $O/gpu-host.sh
  others
  setsid nohup bash -c "( while :; do nvidia-smi --query-compute-apps=pid,name --format=csv,noheader; sleep 0.5; done ) > $L/who_app.log & w=\$!; bash $O/gpu-host.sh app mp2 16 cutensor > $L/app.txt 2>&1; kill \$w; echo finished >> $L/app.txt" > /dev/null 2>&1 < /dev/null &
  echo "app started $!, see $L/app.txt" ;;
esac
