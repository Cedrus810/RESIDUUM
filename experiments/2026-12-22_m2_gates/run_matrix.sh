#!/usr/bin/env bash
# gpu-host, repo root: tests/contract_suite/test_matrix.cu on every shape, one log per shape.
# At most two processes at a time (each checks with 8 host threads).
export LD_LIBRARY_PATH=/usr/local/cuda-13.4/lib64
B=${1:-build_gates} L=${2:-logs_gates}/matrix; mkdir -p "$L"
one() { "$B/test_matrix" "$1" "$2" > "$L/$1_$2.csv" 2> "$L/$1_$2.err"; echo "$1 $2 rc=$? $(tail -n1 "$L/$1_$2.err")"; }
export -f one; export B L
{ for i in $(seq 0 7); do echo small "$i"; done; for i in $(seq 11 -1 0); do echo large "$i"; done; } |
  xargs -P 2 -L 1 bash -c 'one $0 $1'
