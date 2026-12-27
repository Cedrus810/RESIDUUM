#!/usr/bin/env bash
# Usage: test.sh DIR EXPECT. DIR holds libresiduum_interpose.so, client and client_static
# (cuBLAS linked statically). EXPECT = path of finite data on this GPU: emulated | native.
set -eo pipefail
D=$(cd "$1" && pwd) want=$2 W=$(mktemp -d "$1/run.XXXX"); trap 'rm -rf "$W"' EXIT
unset RESIDUUM_INTERPOSE RESIDUUM_INTERPOSE_LOG RESIDUUM_INTERPOSE_TIMES RESIDUUM_INTERPOSE_SAVE RESIDUUM_INTERPOSE_SAVE_GB RESIDUUM_INTERPOSE_SAVE_EVERY RESIDUUM_INTERPOSE_REFUSE RESIDUUM_TUNING RESIDUUM_WORKSPACE_MB CUBLAS_EMULATE_DOUBLE_PRECISION
fail() { echo "FAIL $*"; exit 1; }
pre() { env LD_PRELOAD="$D/libresiduum_interpose.so" "$@"; }
count() { grep -c "$1" "$2" || true; }
calls=$("$D/client" "$W/base" | tail -n1) # cuBLAS prints its own messages first
# Loaded but not switched on: the same bits everywhere, nothing logged.
pre RESIDUUM_INTERPOSE_LOG="$W/off.log" "$D/client" "$W/off" > /dev/null
cmp "$W/base.same" "$W/off.same"; cmp "$W/base.free" "$W/off.free"; [ ! -s "$W/off.log" ] || fail "active without RESIDUUM_INTERPOSE=1"
echo "PASS preload without RESIDUUM_INTERPOSE: bit-identical"
# Switched on. The client checks finite results; one log line per call, so residuum's own
# cuBLAS calls were not intercepted.
got=$(pre RESIDUUM_INTERPOSE=1 RESIDUUM_INTERPOSE_LOG="$W/on.log" "$D/client" "$W/on" | tail -n1); [ "$got" = "$calls" ]
cmp "$W/base.same" "$W/on.same"
[ "$(wc -l < "$W/on.log")" = "$calls" ] || fail "$(wc -l < "$W/on.log") log lines for $calls calls"
[ "$(count "\"path\":\"$want\"" "$W/on.log")" -ge 1000 ] || fail "finite data did not run $want"
[ "$(count 'graph capture' "$W/on.log")" = 1 ] && [ "$(count 'math mode' "$W/on.log")" = 2 ] && [ "$(count 'alpha = 0' "$W/on.log")" = 2 ] || fail "reasons"
[ "$want" = native ] || [ "$(count 'non-finite' "$W/on.log")" = 3 ] || fail "Inf / NaN"
[ "$(count "\"type\":\"z\".*\"path\":\"$want\"" "$W/on.log")" -ge 9 ] && [ "$(count '"type":"z"' "$W/on.log")" = 12 ] || fail "complex calls"
echo "PASS RESIDUUM_INTERPOSE=1: $calls calls, each seen once; Inf/NaN, capture, pedantic, alpha = 0, bad arguments bit-identical"
# The same with stage times: the results do not change, and every line is valid JSON.
[ "$(count '"ms":' "$W/on.log")" = 0 ] || fail "times without RESIDUUM_INTERPOSE_TIMES"
pre RESIDUUM_INTERPOSE=1 RESIDUUM_INTERPOSE_TIMES=1 RESIDUUM_INTERPOSE_LOG="$W/ms.log" "$D/client" "$W/ms" > /dev/null
cmp "$W/on.same" "$W/ms.same"; cmp "$W/on.free" "$W/ms.free"
python3 -B - "$W/ms.log" "$calls" <<'P' || fail "stage times"
import json, sys
calls = [json.loads(l) for l in open(sys.argv[1])]
assert len(calls) == int(sys.argv[2]), len(calls)
for c in calls:
    if c["path"] == "cublas": # not ours, nothing was measured
        assert "ms" not in c, c
        continue
    ms = c["ms"]
    assert ms["total"] > 0 and all(t >= 0 for t in ms.values()), c
    # The stages lie inside the total. Events tick in 0.5 us; each stage has two.
    assert sum(ms.values()) - ms["total"] <= ms["total"] + .01, c
    assert c["path"] != "native" or ms["native"] > 0, c
P
echo "PASS RESIDUUM_INTERPOSE_TIMES=1: same results, stage times for every call"
# Saving operands: nothing without a budget, then every 50th call, never beyond the budget.
mkdir "$W/none" "$W/save" "$W/small"
pre RESIDUUM_INTERPOSE=1 RESIDUUM_INTERPOSE_SAVE="$W/none" "$D/client" "$W/s0" > /dev/null
[ -z "$(ls "$W/none")" ] || fail "saved without RESIDUUM_INTERPOSE_SAVE_GB"
pre RESIDUUM_INTERPOSE=1 RESIDUUM_INTERPOSE_SAVE="$W/save" RESIDUUM_INTERPOSE_SAVE_GB=1 RESIDUUM_INTERPOSE_SAVE_EVERY=50 "$D/client" "$W/s1" > /dev/null
cmp "$W/on.same" "$W/s1.same"; cmp "$W/on.free" "$W/s1.free"
pre RESIDUUM_INTERPOSE=1 RESIDUUM_INTERPOSE_SAVE="$W/small" RESIDUUM_INTERPOSE_SAVE_GB=0.002 "$D/client" "$W/s2" > /dev/null
python3 -B - "$W/save" "$W/small" <<'P' || fail "saved operands"
import json, pathlib, sys
def check(d):
    files = sorted(pathlib.Path(d).iterdir())
    total = 0
    for f in files:
        head, _, data = f.read_bytes().partition(b"\n")
        h = json.loads(head)
        assert len(data) == 8 * h["k"] * (h["m"] + h["n"]), f
        total += len(data)
    return [int(f.stem[4:]) for f in files], total
calls, _ = check(sys.argv[1])
assert len(calls) >= 20 and calls == list(range(0, 50 * len(calls), 50)), calls
calls, total = check(sys.argv[2])
assert calls and 0 < total <= 2e6, (calls, total)
P
[ -z "$KEEP" ] || cp -r "$W/save" "$KEEP"
echo "PASS RESIDUUM_INTERPOSE_SAVE: same results, whole files, within the budget"
# residuum refuses after its proof: everything comes from cuBLAS.
pre RESIDUUM_INTERPOSE=1 RESIDUUM_INTERPOSE_REFUSE=1 RESIDUUM_INTERPOSE_LOG="$W/ref.log" "$D/client" "$W/ref" > /dev/null
cmp "$W/base.same" "$W/ref.same"; cmp "$W/base.free" "$W/ref.free"; [ "$(count '"path":"cublas"' "$W/ref.log")" = "$calls" ] || fail "refusal"
echo "PASS every call refused by residuum: bit-identical to cuBLAS"
# The caller asked cuBLAS to emulate: left alone.
env CUBLAS_EMULATE_DOUBLE_PRECISION=1 "$D/client" "$W/ebase" > /dev/null
pre CUBLAS_EMULATE_DOUBLE_PRECISION=1 RESIDUUM_INTERPOSE=1 RESIDUUM_INTERPOSE_LOG="$W/emu.log" "$D/client" "$W/emu" > /dev/null
cmp "$W/ebase.same" "$W/emu.same"; cmp "$W/ebase.free" "$W/emu.free"; [ "$(count '"path":"cublas"' "$W/emu.log")" = "$calls" ] || fail "emulation"
echo "PASS CUBLAS_EMULATE_DOUBLE_PRECISION=1 is respected"
if [ -x "$D/client_static" ]; then
  "$D/client_static" "$W/sbase" > /dev/null
  pre RESIDUUM_INTERPOSE=1 RESIDUUM_INTERPOSE_LOG="$W/static.log" "$D/client_static" "$W/static" > /dev/null
  cmp "$W/sbase.same" "$W/static.same"; cmp "$W/sbase.free" "$W/static.free"; [ ! -s "$W/static.log" ] || fail "static program intercepted"
  echo "PASS statically linked cuBLAS: not intercepted, unchanged"
fi
echo "ALL TASK 24 TESTS PASSED"
