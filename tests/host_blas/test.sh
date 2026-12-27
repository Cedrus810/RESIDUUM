#!/usr/bin/env bash
# Usage: test.sh DIR EXPECT. DIR from build.sh. EXPECT = who computes finite products when the
# GPU is allowed to: gpu | cpu (this GPU is not supported).
set -eo pipefail
D=$(cd "$1" && pwd) want=$2 W=$(mktemp -d "$1/run.XXXX"); trap 'rm -rf "$W"' EXIT
unset ${!RESIDUUM_*} OPENBLAS_NUM_THREADS MKL_NUM_THREADS OMP_NUM_THREADS
fail() { echo "FAIL $*"; exit 1; }
count() { grep -c "$1" "$2" || true; }
one() ( # a subshell for each ABI, both at the same time
  abi=$1 W=$W/$1; mkdir "$W"
  other=$([ $abi = lp64 ] && echo ilp64 || echo lp64); X=$D/host_client_$abi; L=$D/libresiduum_blas_$abi.so
  odd=$(nm -D --defined-only "$L" | awk '{print $NF}' | grep -vE "$([ $abi = lp64 ] && echo '^(scipy_)?(cblas_dgemm|dgemm_)$' || echo '^(scipy_)?(cblas_)?dgemm(_64_?|64_)$')" || true)
  [ -z "$odd" ] || fail "$abi exports $odd"
  calls=$("$X" "$W/base" cpu)
  # run NAME EXPECT VARIABLES...: the client with the preload, log and results in $W/NAME.*
  run() { local name=$1 who=$2; shift 2; got=$(env LD_PRELOAD="$L" RESIDUUM_HOST_LOG="$W/$name.log" "$@" "$X" "$W/$name" "$who" 2> "$W/$name.err") || { cat "$W/$name.err"; fail "$abi $name"; }; [ "$got" = "$calls" ] || fail "$abi $name: calls"; }
  run off cpu; cmp "$W/base" "$W/off"; [ ! -s "$W/off.log" ] || fail "active without RESIDUUM_HOST=1"
  run plain cpu RESIDUUM_HOST=1; cmp "$W/base" "$W/plain"
  [ "$(count '"path":"cpu"' "$W/plain.log")" = "$calls" ] && [ "$(count 'no data file' "$W/plain.log")" -gt 400 ] || fail "$abi: without a data file"
  echo "PASS $abi: off, and without a data file: all $calls calls to the original, bit-identical"
  run force "$want" RESIDUUM_HOST=1 RESIDUUM_HOST_FORCE=1
  [ "$(count '"path":"' "$W/force.log")" = "$calls" ] || fail "$abi: one line per call"
  if [ "$want" = gpu ]; then
    [ "$(count '"path":"cpu"' "$W/force.log")" = 10 ] || fail "$abi: special calls"
    grep -v '"path":"gpu"' "$W/force.log" | sed 's/.*"why":"\([^"]*\)".*/\1/' | grep -v device | sort | uniq -c | sed "s/^/  $abi, to the original:/"
  else cmp "$W/base" "$W/force"; fi
  echo "PASS $abi: $want computes finite products, the original NaN, Inf, unprovable, bad and empty ones"
  # In blocks of 32 columns with 3 copy threads per direction: right results, one block to the original.
  run pipe "$want" RESIDUUM_HOST=1 RESIDUUM_HOST_FORCE=1 RESIDUUM_HOST_PIPELINE=3:32
  if [ "$want" = gpu ]; then
    [ "$(count '"path":"gpu".*"blocks":[2-9]' "$W/pipe.log")" -ge 200 ] && [ "$(count '"blocks":4' "$W/pipe.log")" -ge 1 ] || fail "$abi: blocks"
    [ "$(count '"blocks":[1-9]' "$W/force.log")" = 0 ] || fail "$abi: blocks without RESIDUUM_HOST_PIPELINE"
  else cmp "$W/base" "$W/pipe"; fi
  run typo "$want" RESIDUUM_HOST=1 RESIDUUM_HOST_FORCE=1 RESIDUUM_HOST_PIPELINE=8; cmp "$W/force" "$W/typo"; grep -q 'not threads:columns' "$W/typo.err" || fail "$abi: malformed RESIDUUM_HOST_PIPELINE"
  echo "PASS $abi: RESIDUUM_HOST_PIPELINE, blocks of columns with overlapping transfers"
  got=$(env LD_PRELOAD="$D/libresiduum_blas_$other.so" RESIDUUM_HOST=1 RESIDUUM_HOST_FORCE=1 RESIDUUM_HOST_LOG="$W/other.log" "$X" "$W/other" cpu)
  cmp "$W/base" "$W/other"; [ ! -s "$W/other.log" ] || fail "$other received calls of $abi"
  echo "PASS $abi: the $other library sees nothing"
  # Data files, with the fingerprint that the forced run wrote.
  file() { python3 -B - "$W/force.log" "$1" "$2" "$3" > "$W/$4" <<'P'
import json, sys
h = next(j for j in map(json.loads, open(sys.argv[1])) if "device" in j)
h["threads"] += int(sys.argv[4])
print("residuum-host-tuning 1", *(f"{k} {h[k]}" for k in ("device", "version", "cpu", "threads", "blas")),
      "gpu_ms " + sys.argv[2], "cpu_ms " + sys.argv[3], sep="\n")
P
  }
  file "0 0 0 0 0" "1 0" 0 t.fast; file "1 0 0 0 0" "0 0" 0 t.slow; file "0 0 0 0 0" "1 0" 1 t.threads; echo junk > "$W/t.junk"
  run fast "$want" RESIDUUM_HOST=1 RESIDUUM_HOST_TUNING="$W/t.fast"; cmp "$W/force" "$W/fast"
  run slow cpu RESIDUUM_HOST=1 RESIDUUM_HOST_TUNING="$W/t.slow"; [ "$(count 'CPU is faster' "$W/slow.log")" -gt 400 ] || fail "$abi: slow GPU"
  for bad in threads junk; do
    run bad cpu RESIDUUM_HOST=1 RESIDUUM_HOST_TUNING="$W/t.$bad"; [ "$(count 'RESIDUUM_HOST_TUNING ignored' "$W/bad.err")" = 1 ] || fail "$abi: data file $bad"; done
  echo "PASS $abi: the data file decides; one of another setup, or a broken one, is refused"
)
one lp64 & a=$!; one ilp64 & b=$!; wait $a || exit 1; wait $b || exit 1
echo "ALL TASK 25 HOST TESTS PASSED"
