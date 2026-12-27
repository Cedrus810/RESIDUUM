#!/usr/bin/env python3
"""Turns the CSV of benchmarks/gemm/crossover.cu (run without argument) into the data file
that residuum_load_tuning reads.

    fit.py crossover.csv > tools/autotune/data/<gpu>.txt

Model in ms, least squares on the relative error, coefficients >= 0:
    ours   = c0 + c1 * batch * (m + n) * k + c2 * batch * m * n
    native = d0 + d1 * batch * m * n * k
On stderr: how much slower than the better path the choice of the model is, per case.
"""
import csv
import sys

import numpy as np

from least_squares import fit


lines = open(sys.argv[1]).read().splitlines()
about = dict(l[2:].split(" ", 1) for l in lines if l.startswith("# "))
rows = list(csv.DictReader(l for l in lines if not l.startswith("#")))
m, n, k, b, ours, native = (np.array([float(r[c]) for r in rows])
                            for c in ("m", "n", "k", "batch", "ours_ms", "native_ms"))
one = np.ones(len(rows))
cols_o, cols_n = [one, b * (m + n) * k, b * m * n], [one, b * m * n * k]
co, cn = fit(cols_o, ours), fit(cols_n, native)
print("residuum-tuning 1")
print(f"# {sys.argv[1]}: cuBLAS {about['cublas']}, CUDA driver {about['driver_cuda']}")
print("device", about["device"])
print("version", about["version"])
print("ours_ms", *(f"{x:.6g}" for x in co))
print("native_ms", *(f"{x:.6g}" for x in cn))
pick_native = np.stack(cols_n, 1) @ cn < np.stack(cols_o, 1) @ co
loss = np.where(pick_native, native, ours) / np.minimum(ours, native)
print(f"{len(rows)} cases, native chosen in {pick_native.sum()}, wrong choice in "
      f"{(loss > 1).sum()}, worst {loss.max():.2f}x", file=sys.stderr)
for i in np.argsort(-loss)[: (loss > 1).sum()]:
    print(f"  {m[i]:.0f} x {n[i]:.0f} x {k[i]:.0f}, batch {b[i]:.0f}: ours {ours[i]:.3f} ms, "
          f"native {native[i]:.3f} ms, chosen {'native' if pick_native[i] else 'ours'}",
          file=sys.stderr)
