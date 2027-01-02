#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
d=experiments/2026-12-29_nativelevel_budget
tmp=$(mktemp -d)
g++ -std=c++20 -O3 -fopenmp -Isrc "$d/check.cpp" -o "$tmp/check"
printf '4096 3 20\n2048 1 15\n' | OMP_NUM_THREADS=1 "$tmp/check" > "$tmp/control.csv"
cp "$tmp/control.csv" "$d/control.csv"
