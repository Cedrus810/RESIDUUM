#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
d=experiments/2026-12-29_nativelevel_budget
tmp=$(mktemp -d)
g++ -std=c++20 -O3 -fopenmp -Isrc "$d/check.cpp" -o "$tmp/check"
awk -F, 'NR>1 && $1==0 {print $2,$3,$8}' "$d/probe.csv" | OMP_NUM_THREADS=2 "$tmp/check" > "$tmp/check.csv"
test "$(wc -l < "$tmp/check.csv")" = 13
cp "$tmp/check.csv" "$d/check.csv"
