#!/usr/bin/env bash
# build.sh OUT PREV: everything touched here, on top of the objects PREV/obj. gpu-host, repo root.
set -eo pipefail
O=${1:?out} PREV=${2:?previous build} C=/usr/local/cuda-13.4 G=third_party/GEMMul8; mkdir -p "$O/obj"
F="-O3 -std=c++20 -arch=sm_120 --expt-relaxed-constexpr --expt-extended-lambda -Isrc -Iinclude -Itests -Ithird_party/cutlass/include"
[ "$O" = "$PREV" ] || cp -p "$PREV"/obj/*.o "$O/obj/"; p=(); par() { local x; for x in "${p[@]}"; do wait "$x"; done; p=(); }
for f in blas/gemm/dgemm blas/gemm/dgemm_m1 blas/batched/dgemm_batched runtime/runtime dispatcher/features/product_stats dispatcher/features/scan_stats kernels/sm120/{repair/repair,int8_gemm/modgemm,encode/encode,guard/guard,strassen/strassen}; do $C/bin/nvcc $F -c src/$f.cu -o $O/obj/$(basename $f).o & p+=($!); done
for f in planner certify tuning; do g++ -O2 -std=c++20 -Isrc -Iinclude -c src/dispatcher/planner/$f.cpp -o $O/obj/$f.o & p+=($!); done
g++ -O3 -std=c++20 -c tests/common/generators.cpp -o $O/obj/generators.o & p+=($!)
g++ -O3 -march=native -std=gnu++20 -c benchmarks/gemm/sample_error.cpp -o $O/sample_error.o & p+=($!); par
$C/bin/nvcc $F -I$G/include benchmarks/gemm/bench_loop.cu $O/obj/*.o $G/lib/libgemmul8.a -lcublas -lcublasLt -lcuda -lnvidia-ml -ldl -o $O/bench_loop & p+=($!)
$C/bin/nvcc $F benchmarks/gemm/bench_contract.cu $O/obj/*.o $O/sample_error.o -lcublas -lnvidia-ml -o $O/bench_contract & p+=($!)
$C/bin/nvcc $F tests/contract_suite/test_matrix.cu $O/obj/*.o -lcublas -o $O/test_matrix & p+=($!)
for b in probe_encode probe_pack; do $C/bin/nvcc $F benchmarks/gemm/$b.cu $O/obj/*.o -lcublas -lnvidia-ml -o $O/$b & p+=($!); done
for t in test_batched test_modgemm test_modgemm_tma test_runtime test_v0 test_abook_m1 test_contract test_fallback test_dgemm_shapes test_epilogue; do $C/bin/nvcc $F tests/gpu/$t.cu $O/obj/*.o -lcublas -o $O/$t & p+=($!); done
par; echo "built $O"
