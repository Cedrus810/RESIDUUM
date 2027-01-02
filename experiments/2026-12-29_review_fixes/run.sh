#!/usr/bin/env bash
# gpu-host, repo root. The fixes of the review of 2026-12-29 on the RTX 5090. Repeat after an interruption.
#   run.sh build | probe | test | alone
set -o pipefail
D=experiments/2026-12-29_review_fixes C=/usr/local/cuda-13.4
export OUT=build_fix PREV=build_nl LD_LIBRARY_PATH=$C/lib64
mkdir -p $D/raw $OUT/abi/pic
case ${1:?step} in
build)
  # V1 includes none of the changed files; it alone takes minutes.
  [ -f $OUT/abi/pic/fused_v1.o ] || cp -p build_nl/abi/pic/fused_v1.o $OUT/abi/pic/
  touch $OUT/abi/pic/fused_v1.o
  { bash experiments/2026-12-23_zgemm/build.sh build && bash experiments/2026-12-23_zgemm/build_abi.sh build; } 2>&1 | tee $D/raw/build.log ;;
probe) # the library from before the fix, then the new one
  for b in build_nl $OUT; do
    gcc -std=c11 -Iinclude -isystem $C/include $D/probe.c -L$b/abi -lresiduum -L$C/lib64 -lcudart -Wl,-rpath,"$PWD/$b/abi" -o $OUT/probe_$b || exit 1
    echo "== $b"; timeout 60 $OUT/probe_$b
  done 2>&1 | tee $D/raw/probe.log ;;
test) { bash experiments/2026-12-23_zgemm/build.sh test; bash experiments/2026-12-23_zgemm/build_abi.sh test; timeout 60 $OUT/abi/c_client; echo "c_client rc=$?"; } 2>&1 | tee $D/raw/test.log ;;
alone) bash experiments/2026-12-23_zgemm/build.sh alone 2>&1 | tee $D/raw/alone.log ;; # fills the memory
esac
