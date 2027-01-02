#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
d=experiments/2026-12-29_nativelevel_budget
tmp=$(mktemp -d)
g++ -std=c++20 -O3 -Isrc "$d/probe.cpp" -o "$tmp/probe"
python3 -B - <<'PY' | "$tmp/probe" > "$tmp/out.csv"
import csv,re
with open('experiments/2026-12-28_two_fights/raw/results.csv') as f:
    rows=[x for x in csv.DictReader(f) if x['method']=='residuum' and x['process']=='0']
assert len(rows)==12
for seed in (0,100):
    for r in rows:
        print(seed,r['n'],['uniform','normal','phi=2','phi=4'].index(r['dist']),*re.match(r's=(\d+) q=(\d+)\+(\d+)',r['note']).groups())
PY
cp "$tmp/out.csv" "$d/probe.csv"
