#!/usr/bin/env python3
"""The data file of the host BLAS adapter (RESIDUUM_HOST_TUNING) from the measurements of
benchmarks/host/run.sh.

    fit_host.py cpu.csv gpu.csv log.jsonl > tuning.txt

Model in ms, least squares on the relative error, coefficients >= 0:
    gpu = c0 + c1 (m + n) k + c2 m n + c3 m n k + c4 m n [beta != 0]
    cpu = d0 + d1 m n k
On stderr: how much slower than the better side the choice of the model is, per case.
"""
import csv
import json
import sys

import numpy as np

from least_squares import fit

cpu, gpu = (list(csv.DictReader(open(p))) for p in sys.argv[1:3])
key = lambda r: tuple(float(r[c]) for c in ("m", "n", "k", "beta"))
if [key(r) for r in cpu] != [key(r) for r in gpu]:
    sys.exit("the two runs did not measure the same products")
log = [json.loads(l) for l in open(sys.argv[3])]
where = next(l for l in log if "device" in l)
if refused := [l for l in log if l.get("path") == "cpu"]:
    sys.exit(f"{len(refused)} products were not computed by the GPU: {refused[0]['why']}")
m, n, k, beta = np.array([key(r) for r in cpu]).T
t_cpu, t_gpu = (np.array([float(r["ms_median"]) for r in x]) for x in (cpu, gpu))
one = np.ones(len(m))
cols_g, cols_c = [one, (m + n) * k, m * n, m * n * k, m * n * (beta != 0)], [one, m * n * k]
g, c = fit(cols_g, t_gpu), fit(cols_c, t_cpu)
print("residuum-host-tuning 1")
for name in ("device", "version", "cpu", "threads", "blas"):
    print(name, where[name])
print("gpu_ms", *(f"{x:.6g}" for x in g))
print("cpu_ms", *(f"{x:.6g}" for x in c))
pick_gpu = np.stack(cols_g, 1) @ g < np.stack(cols_c, 1) @ c
loss = np.where(pick_gpu, t_gpu, t_cpu) / np.minimum(t_cpu, t_gpu)
print(f"{len(m)} cases, GPU chosen in {pick_gpu.sum()}, wrong choice in {(loss > 1).sum()}, "
      f"worst {loss.max():.2f}x", file=sys.stderr)
for i in range(len(m)):
    print(f"  {m[i]:.0f} x {n[i]:.0f} x {k[i]:.0f}, beta {beta[i]:.0f}: CPU {t_cpu[i]:.3f} ms, GPU "
          f"{t_gpu[i]:.3f} ms, chosen {'GPU' if pick_gpu[i] else 'CPU'}"
          + (f", {loss[i]:.2f}x slower than the other" if loss[i] > 1 else ""), file=sys.stderr)
