#!/usr/bin/env bash
# gpu-host, repo root. Steps in order: build | test | bench | app.
# build: CPU only. test: may share the GPU. bench: waits for a quiet GPU by itself.
# app: needs the GPU alone.
set -o pipefail
C=/usr/local/cuda-13.4 O=build_m3 OLD=build_t23 L=logs_m3
F="-O3 -std=c++20 -arch=sm_120 --expt-relaxed-constexpr --expt-extended-lambda -Isrc -Iinclude -Itests -Ithird_party/cutlass/include"
mkdir -p $O/obj $L
all() { local p rc=0; for p in "$@"; do wait "$p" || rc=1; done; return $rc; }
case $1 in
build)
  cp -p $OLD/obj/*.o $O/obj/; p=()
  for f in blas/gemm/dgemm blas/batched/dgemm_batched runtime/runtime dispatcher/features/product_stats kernels/sm120/{encode/encode,crt_v0/crt_pack,outlier/outlier_pack,strassen/strassen,int8_gemm/modgemm}; do
    $C/bin/nvcc $F -c src/$f.cu -o $O/obj/$(basename $f).o & p+=($!); done
  for f in planner certify tuning; do g++ -O2 -std=c++20 -Isrc -Iinclude -c src/dispatcher/planner/$f.cpp -o $O/obj/$f.o & p+=($!); done
  g++ -O3 -march=native -std=gnu++20 -c benchmarks/gemm/sample_error.cpp -o $O/sample_error.o & p+=($!)
  all "${p[@]}" || exit 1; p=()
  for t in test_batched test_modgemm test_modgemm_tma test_runtime test_v0 test_abook_m1 test_contract test_fallback test_dgemm_shapes test_epilogue; do $C/bin/nvcc $F tests/gpu/$t.cu $O/obj/*.o -lcublas -o $O/$t & p+=($!); done
  $C/bin/nvcc $F tests/contract_suite/test_matrix.cu $O/obj/*.o -lcublas -o $O/test_matrix & p+=($!)
  $C/bin/nvcc $F benchmarks/gemm/bench_contract.cu $O/obj/*.o $O/sample_error.o -lcublas -lnvidia-ml -o $O/bench_contract & p+=($!)
  for v in $O $OLD; do $C/bin/nvcc $F benchmarks/gemm/probe_pack.cu $v/obj/{encode,crt_pack,outlier_pack}.o -lnvidia-ml -o $O/probe_pack_$v & p+=($!); done
  all "${p[@]}" || exit 1
  bash experiments/2026-12-22_m2_task21_abi/build.sh $O/abi | tail -n 2 && bash tests/interpose/build.sh $O/abi $C ;;
test)
  export LD_LIBRARY_PATH=$C/lib64
  sed "s/^B=build_t23 L=logs_t23/B=$O L=$L/; s/build_abi/$O\/abi/g" experiments/2026-12-22_m2_gates/verify.sh > $O/verify.sh
  bash $O/verify.sh test; for t in c_client test_api; do $O/abi/$t > $L/$t.log 2>&1; echo "$t rc=$?"; done
  $O/probe_pack_$O check; bash tests/interpose/test.sh $O/abi emulated 2>&1 | grep -v 'On entry'
  bash experiments/2026-12-22_m2_gates/run_matrix.sh $O $L ;;
bench)
  export LD_LIBRARY_PATH=$C/lib64
  for v in $OLD $O; do echo "== $v"; $O/probe_pack_$v time 4096; done | tee $L/probe_pack.log
  for n in 4096 8192; do for d in 0 1 2 3; do $O/bench_contract $n $d; done; done 2> $L/contract.err | tee $L/contract.csv ;;
app) # water clusters; tensors contracted by cuTENSOR or CuPy, without and with the interposer
  E=/path/to/miniforge3/envs/pyscf-env P=$E/lib/python3.12/site-packages
  export PYTHONDONTWRITEBYTECODE=1 LD_LIBRARY_PATH=$P/nvidia/cu13/lib:$P/cutensor/lib
  for m in ${2:-mp2 hf}; do for w in ${3:-16}; do for e in ${4:-cutensor cupy}; do
    [ $e = cupy ] && export CONTRACT_ENGINE=cupy || unset CONTRACT_ENGINE
    run() { timeout 600 env "$@" $E/bin/python -B benchmarks/application/df_scf.py $w $m ${BASIS:-def2-tzvpp} 2>&1 | grep -v -i warn | tail -n 5; }
    echo "== $m $w $e, native"; run A=1
    j=$PWD/$L/app_${m}_${w}_$e.jsonl; rm -f "$j"; echo "== $m $w $e, RESIDUUM"
    run LD_PRELOAD=$PWD/$O/abi/libresiduum_interpose.so RESIDUUM_INTERPOSE=1 RESIDUUM_TUNING=$PWD/tools/autotune/data/rtx5090.txt RESIDUUM_INTERPOSE_LOG="$j"
  done; done; done ;;
esac
