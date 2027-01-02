#!/usr/bin/env bash
# gpu-host, repo root. build.sh | build.sh test | build.sh alone (test_fallback fills the memory:
# only on a free GPU). Every object comes from the present sources: an object that is older than
# a change of KernelPlan reads the wrong fields. Only V1, which takes minutes, is kept while
# the files it includes (logs_z/v1.deps) are older than it.
set -o pipefail
C=/usr/local/cuda-13.4 O=${OUT:-build_zl} PREV=${PREV:-build_z}; L=logs_${O#build_}; export LD_LIBRARY_PATH=$C/lib64; mkdir -p $O/obj $L
F="-O3 -std=c++20 -arch=sm_120 --expt-relaxed-constexpr --expt-extended-lambda -Isrc -Iinclude -Itests -Ithird_party/cutlass/include"
T="test_zgemm test_runtime test_contract test_batched test_modgemm test_modgemm_tma test_v0 test_abook_m1 test_dgemm_shapes test_epilogue"
p=(); par() { local x bad=0; for x in "${p[@]}"; do wait $x || bad=1; done; p=(); [ $bad = 0 ] || { echo "build failed"; exit 1; }; }
case ${1:-build} in build) renice -n 19 $$ > /dev/null ;; *) # the GPU belongs to whoever is on it
  busy=$(nvidia-smi --query-compute-apps=pid,name --format=csv,noheader); [ -z "$busy" ] || echo "note, the GPU is in use: $busy" ;; esac
case ${1:-build} in
build)
  V1=$PREV/obj/fused_v1.o; [ -f $O/obj/fused_v1.o ] && V1=$O/obj/fused_v1.o
  for f in $(tr -d '\\' < logs_z/v1.deps); do [ -f "$f" ] && [ "$f" -nt $V1 ] && { echo "V1 is out of date: $f"; V1=; break; }; done
  if [ -z "$V1" ]; then $C/bin/nvcc $F -c src/kernels/sm120/crt_fused/fused_v1.cu -o $O/obj/fused_v1.o & p+=($!)
  elif [ $V1 != $O/obj/fused_v1.o ]; then cp -p $V1 $O/obj/; fi
  for f in $(sed -n 's/^SRC="\(.*\)"/\1/p' experiments/2026-12-22_m2_task21_abi/build.sh); do
    case $f in *fused_v1) ;; *) $C/bin/nvcc $F -c $f.cu -o $O/obj/$(basename $f).o & p+=($!) ;; esac; done
  for f in planner certify tuning; do g++ -O2 -std=c++20 -Isrc -Iinclude -c src/dispatcher/planner/$f.cpp -o $O/obj/$f.o & p+=($!); done
  g++ -O2 -std=c++20 -Isrc -Iinclude -c src/arithmetic/reference/gemm_ref.cpp -o $O/obj/gemm_ref.o & p+=($!)
  g++ -O3 -std=c++20 -c tests/common/generators.cpp -o $O/obj/generators.o & p+=($!)
  g++ -O3 -march=native -std=gnu++20 -c benchmarks/gemm/sample_error.cpp -o $O/sample_error.o & p+=($!); par
  for t in $T test_fallback; do $C/bin/nvcc $F tests/gpu/$t.cu $O/obj/*.o -lcublas -o $O/$t & p+=($!); done
  $C/bin/nvcc $F tests/contract_suite/test_matrix.cu $O/obj/*.o -lcublas -o $O/test_matrix & p+=($!)
  bash benchmarks/run_protocol.sh build $O & p+=($!)
  par; echo "built $O" ;;
test)
  for t in $T test_matrix; do ( timeout 115 $O/$t > $L/$t.log 2>&1; echo "$t rc=$? $(tail -n 1 $L/$t.log)" ) & done
  ( timeout 115 $O/test_matrix complex > $L/test_matrix_z.log 2>&1; echo "test_matrix complex rc=$? $(tail -n 1 $L/test_matrix_z.log)" ) &
  for t in test_zgemm test_contract test_batched; do
    ( timeout 115 $C/bin/compute-sanitizer --tool memcheck $O/$t --memcheck > $L/memcheck_$t.log 2>&1; echo "memcheck $t rc=$? $(grep 'ERROR SUMMARY' $L/memcheck_$t.log)" ) & done
  wait ;;
alone) timeout 115 $O/test_fallback > $L/test_fallback.log 2>&1; echo "test_fallback rc=$? $(tail -n 1 $L/test_fallback.log)" ;;
esac
