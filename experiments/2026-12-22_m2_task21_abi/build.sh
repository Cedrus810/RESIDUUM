#!/usr/bin/env bash
# libresiduum.so from source plus the ABI tests. Objects newer than every source file
# are kept (V1 alone takes minutes). Usage (repo root): [NVCC=... CUDA=...] bash .../build.sh OUT
set -eo pipefail
OUT=${1:?out dir}; CUDA=${CUDA:-/usr/local/cuda-13.4}; NVCC=$CUDA/bin/nvcc; mkdir -p "$OUT/pic"
F="-O3 -std=c++20 -arch=sm_120 --expt-relaxed-constexpr --expt-extended-lambda -Isrc -Iinclude -Ithird_party/cutlass/include"
SRC="src/runtime/api src/runtime/runtime src/blas/batched/dgemm_batched src/blas/complex/expand src/kernels/sm120/complex/gaussian src/blas/gemm/dgemm src/blas/gemm/dgemm_m1 src/blas/gemm/epilogue src/dispatcher/features/scan_stats src/dispatcher/features/product_stats src/kernels/native/cublas_native src/kernels/sm120/crt_fused/fused_v1 src/kernels/sm120/crt_v0/crt_pack src/kernels/sm120/encode/encode src/kernels/sm120/encode/scan src/kernels/sm120/guard/guard src/kernels/sm120/int8_gemm/modgemm src/kernels/sm120/outlier/outlier_pack src/kernels/sm120/repair/repair src/kernels/sm120/strassen/strassen"
pids=(); par() { local p; for p in "${pids[@]}"; do wait "$p"; done; pids=(); }
O=()
for f in $SRC; do o=$OUT/pic/$(basename $f).o; O+=("$o")
  if [ -f "$o" ] && [ -z "$(find src include -type f -newer "$o" \( -name '*.h' -o -name '*.cuh' -o -name "$(basename $f).cu" \) | grep -v -E 'src/runtime/|dgemm.h|guard.h' | head -1)" ] && [[ $f =~ fused_v1|modgemm|crt_pack|encode|scan$|strassen|epilogue ]]; then continue; fi
  { $NVCC $F -Xcompiler -fPIC,-fvisibility=hidden -c $f.cu -o "$o.tmp" > "$o.log" 2>&1 && mv "$o.tmp" "$o" || { grep "rror" "$o.log"; exit 1; }; } & pids+=($!)
done
for f in planner certify tuning; do g++ -O2 -std=c++20 -fPIC -fvisibility=hidden -Isrc -Iinclude -c src/dispatcher/planner/$f.cpp -o "$OUT/pic/$f.o" & pids+=($!); O+=("$OUT/pic/$f.o"); done
par
V=$(awk '/VERSION_(MAJOR|MINOR|PATCH)/{printf "%s%s",s,$3; s="."}' include/residuum/version.h)
$NVCC -shared -arch=sm_120 "${O[@]}" -L$CUDA/lib64 -lcublas -Xlinker --version-script=src/runtime/exports.map -Xlinker -soname=libresiduum.so.${V%%.*} -Xlinker --no-undefined -o "$OUT/libresiduum.so.$V"
ln -sf "libresiduum.so.$V" "$OUT/libresiduum.so.${V%%.*}"; ln -sf "libresiduum.so.${V%%.*}" "$OUT/libresiduum.so"
odd=$(nm -D --defined-only "$OUT/libresiduum.so" | awk '{print $NF}' | grep -vE '^residuum_' || true)
[ -z "$odd" ] || { echo "exported by mistake: $odd"; exit 1; }
echo "exports: $(nm -D --defined-only "$OUT/libresiduum.so" | wc -l) symbols, all residuum_*"
gcc -std=c11 -pedantic -Wall -Wextra -Werror -Iinclude -c tests/abi/layout.c -o "$OUT/layout.o"
gcc -std=c11 -Wall -Wextra -Werror -Iinclude -isystem $CUDA/include tests/abi/c_client.c "$OUT/layout.o" -L"$OUT" -lresiduum -L$CUDA/lib64 -lcudart -Wl,-rpath,"\$ORIGIN" -Wl,-rpath-link,$CUDA/lib64 -o "$OUT/c_client"
g++ -O2 -std=c++20 -Isrc -Iinclude -c src/arithmetic/reference/gemm_ref.cpp -o "$OUT/gemm_ref.o"
$NVCC $F -Itests tests/abi/test_api.cu "$OUT/gemm_ref.o" -L"$OUT" -lresiduum -Xlinker -rpath="\$ORIGIN" -Xlinker -rpath-link=$CUDA/lib64 -o "$OUT/test_api"
echo "built $OUT ($V)"
