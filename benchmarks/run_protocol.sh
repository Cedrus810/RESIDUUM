#!/usr/bin/env bash
# Measurements by docs/bench_protocol.md. Repo root, gpu-host. Every step resumes: what is
# already in OUT is skipped, so repeat the same command after an interruption.
#   run_protocol.sh build BUILD                 the programs, linked with BUILD/obj
#   run_protocol.sh synthetic BUILD OUT [N...]  square products, 3 processes
#   run_protocol.sh complex BUILD OUT [N...]    the same for ZGEMM
#   run_protocol.sh real BUILD OUT FILE         saved matrices, bench_loop, 3 processes
#   run_protocol.sh app BUILD OUT NAME ROUNDS COMMAND...
#                                               a program under every method in turn
#   run_protocol.sh capture BUILD OUT NAME GB EVERY COMMAND...
#                                               saves every EVERY-th product of a program, at
#                                               most GB, then checks which method is accurate
# Settings: CUDA, PYENV (app, capture: its cuBLAS and cuTENSOR), METHODS (app).
set -o pipefail
C=${CUDA:-/usr/local/cuda-13.4} G=third_party/GEMMul8
STEP=${1:?step} B=${2:?build dir}; shift 2
others() { nvidia-smi --query-compute-apps=pid --format=csv,noheader; }
# Clocks, power, temperature, memory and processes, once a second, until stopped.
watch_gpu() {
  while :; do
    echo "$(date +%s.%N),$(nvidia-smi --query-gpu=clocks.sm,power.draw,temperature.gpu,memory.used --format=csv,noheader,nounits | tr -d ' '),$(others | tr '\n' ' ')"
    sleep 1
  done >> "$1"
}
record() { # what the numbers belong to
  { echo "== $(date '+%F %T') $*"
    nvidia-smi --query-gpu=name,driver_version,power.limit --format=csv,noheader
    "$C/bin/nvcc" --version | tail -n 1; echo "GEMMul8 $(cat $G/COMMIT)"; echo "build $(realpath "$B")"
    env | grep -E '^(CUBLAS|GEMMUL8|RESIDUUM|CUDA|LD_LIBRARY_PATH|CONTRACT)' | sort; } >> "$OUT/environment.txt"
}
python_env() {
  E=${PYENV:?PYENV: prefix of the Python environment}
  P=("$E"/lib/python3.*/site-packages/cupy); P=${P[0]%/cupy} # conda also has a link python3.1
  export PYTHONDONTWRITEBYTECODE=1 LD_LIBRARY_PATH=$P/nvidia/cu13/lib:$P/cutensor/lib PATH=$E/bin:$PATH
}
case $STEP in
build)
  F="-O3 -std=c++20 -arch=${ARCH:-sm_120} --expt-relaxed-constexpr --expt-extended-lambda -Isrc -Iinclude -I$G/include"
  L="$G/lib/libgemmul8.a -L$C/lib64 -lcublas -lcublasLt -lcuda -lnvidia-ml -ldl"
  g++ -O3 -march=native -std=gnu++20 -c benchmarks/gemm/sample_error.cpp -o "$B/sample_error.o" || exit 1
  p=()
  for f in bench_protocol bench_loop check_saved; do
    "$C/bin/nvcc" $F benchmarks/gemm/$f.cu "$B"/obj/*.o "$B/sample_error.o" $L -o "$B/$f" & p+=($!); done
  for x in "${p[@]}"; do wait "$x" || exit 1; done; echo "built $B" ;;
synthetic|complex|real)
  OUT=${1:?out dir}; shift; mkdir -p "$OUT"
  export LD_LIBRARY_PATH=$C/lib64
  unset CUBLAS_EMULATE_DOUBLE_PRECISION CUBLAS_EMULATION_STRATEGY CUBLAS_FIXEDPOINT_EMULATION_MANTISSA_BIT_COUNT
  record "$STEP" "$@"
  watch_gpu "$OUT/gpu.csv" & w=$!; trap 'kill $w 2>/dev/null' EXIT
  rc=0
  if [ $STEP = real ]; then
    for q in 0 1 2; do
      o=$OUT/loop_$(basename "${1:?matrix file}")_$q.log
      grep -q 'mantissa bits$' "$o" 2>/dev/null && continue
      "$B/bench_loop" "$@" > "$o" 2>> "$OUT/run.log" || rc=1
    done
  else
    [ $# -gt 0 ] || set -- 2048 4096 8192
    R=results T=table Z=(); [ $STEP = synthetic ] || { R=results_z T=table_z Z=(- -1 z); }
    for n in "$@"; do for q in 0 1 2; do
      echo "== $(date '+%F %T') n=$n process=$q" >> "$OUT/run.log"
      "$B/bench_protocol" "$OUT/$R.csv" "$n" $q "${Z[@]}" 2>> "$OUT/run.log" || { rc=1; echo "n=$n process=$q failed" | tee -a "$OUT/run.log"; }
    done; done
    python3 -B tools/report/bench_table.py "$OUT/$R.csv" ${Z:+--complex} > "$OUT/$T.md" || rc=1
  fi
  exit $rc ;;
capture) # accuracy only: other processes on the GPU do no harm
  OUT=$(realpath -m "${1:?out dir}") NAME=${2:?name} GB=${3:?GB} EVERY=${4:?every}; shift 4
  python_env; B=$(realpath "$B"); D=$OUT/$NAME-saved; mkdir -p "$D"; record capture "$NAME" "$@"
  if [ ! -f "$D.log" ] || ! grep -q '^status rc=0' "$D.log"; then
    rm -f "$D"/call*.bin "$D"/call*.bin.part
    env LD_PRELOAD="$B/abi/libresiduum_interpose.so" RESIDUUM_INTERPOSE=1 RESIDUUM_TUNING="$PWD/tools/autotune/data/rtx5090.txt" \
      RESIDUUM_INTERPOSE_SAVE="$D" RESIDUUM_INTERPOSE_SAVE_GB="$GB" RESIDUUM_INTERPOSE_SAVE_EVERY="$EVERY" "$@" > "$D.log" 2>&1
    echo "status rc=$?" >> "$D.log"
  fi
  tail -n 1 "$D.log"; echo "$(find "$D" -maxdepth 1 -name 'call*.bin' | wc -l) products, $(du -sh "$D" | cut -f1) in $D"
  LD_LIBRARY_PATH=$C/lib64 "$B/check_saved" "$D"/call*.bin > "$D.csv" 2> "$D.txt"; rc=$?
  cat "$D.txt"; exit $rc ;;
app)
  OUT=${1:?out dir} NAME=${2:?name} ROUNDS=${3:?rounds}; shift 3
  python_env
  OUT=$(realpath -m "$OUT") B=$(realpath "$B"); D=$OUT/$NAME; mkdir -p "$D"; record app "$NAME" "$@"
  read -ra M <<< "${METHODS:-native@cutensor native@cupy residuum@cutensor emulated-performant@cutensor emulated-eager@cutensor gemmul8-15@cutensor gemmul8-20@cutensor residuum-times@cutensor}"
  for ((r = 0; r < ROUNDS; ++r)); do for ((i = 0; i < ${#M[@]}; ++i)); do
    m=${M[(i + r) % ${#M[@]}]} # another method starts each round
    # Waits for every call to log its stages: once, and not to be compared.
    [ $r -gt 0 ] && [ "${m%@*}" = residuum-times ] && continue
    o=$D/${r}_$m; grep -q '^status ' "$o.log" 2>/dev/null && continue
    V=(); [ "${m#*@}" = cupy ] && V+=(CONTRACT_ENGINE=cupy)
    case ${m%@*} in
    native) ;;
    residuum|residuum-times) [ "${m%@*}" = residuum ] || V+=(RESIDUUM_INTERPOSE_TIMES=1)
      V+=(LD_PRELOAD="$B/abi/libresiduum_interpose.so" RESIDUUM_INTERPOSE=1 RESIDUUM_TUNING="$PWD/tools/autotune/data/rtx5090.txt" RESIDUUM_INTERPOSE_LOG="$o.jsonl") ;;
    emulated-*) V+=(CUBLAS_EMULATE_DOUBLE_PRECISION=1 CUBLAS_EMULATION_STRATEGY="${m#emulated-}"); V[-1]=${V[-1]%@*} ;;
    gemmul8-*) n=${m#gemmul8-}; V+=(LD_PRELOAD="$PWD/$G/lib/libgemmul8.so" GEMMUL8_BACKEND_GEMM=INT8 GEMMUL8_NUM_MOD_D_GEMM="${n%@*}" GEMMUL8_FASTMODE_D_GEMM=1) ;;
    *) echo "unknown method $m"; exit 2 ;;
    esac
    while :; do
      while [ -n "$(others)" ]; do sleep 1; done
      rm -f "$o.jsonl" "$o.gpu"
      watch_gpu "$o.gpu" & w=$!
      echo "$m: ${V[*]} $*" > "$o.log"
      timeout "${LIMIT:-600}" env "${V[@]}" "$@" >> "$o.log" 2>&1; rc=$?
      kill $w; wait $w 2>/dev/null
      # More than one process at the same time: somebody else was there.
      awk -F, '{ if (split($6, x, " ") > 1) bad = 1 } END { exit bad }' "$o.gpu" && break
      echo "$(date '+%F %T') $o: GPU shared, repeated" | tee -a "$OUT/run.log"
    done
    echo "status rc=$rc peak_mib=$(awk -F, '$5 > x { x = $5 } END { print x + 0 }' "$o.gpu")" >> "$o.log"
    echo "$(date '+%F %T') $o rc=$rc" | tee -a "$OUT/run.log"
  done; done
  python3 -B tools/report/app_table.py "$D" > "$D/table.md" ;;
*) echo "unknown step $STEP"; exit 2 ;;
esac
