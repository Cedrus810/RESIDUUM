#!/usr/bin/env python3
"""report.py RAWDIR: speed against native SGEMM, median over all processes; [p10, p90] of the fused product."""
import collections
import csv
import pathlib
import statistics as st
import sys

t, by, shape = collections.defaultdict(list), collections.defaultdict(list), {}
for path in sorted(pathlib.Path(sys.argv[1]).glob("p?.csv")):
    for r in csv.DictReader(open(path)):
        shape[r["name"]] = r["op"], int(r["M"]), int(r["N"]), int(r["K"])
        t[r["name"], r["method"]].append(float(r["ms"]))
        by[r["name"], r["method"], r["process"]].append(float(r["ms"]))
print("| 形状 | 原生 ms | 原生 TFLOP/s | 单次 TF32 | 分离版，权重固定 | 融合版，权重固定 | 接口，权重固定 | 融合版，全部打包 | 接口，全部打包 | 各进程最小 | "
      "融合版 ms [p10, p90] | 内核 TOPS | pack_A 占比 |\n|" + "---|"*13)
for name, (op, m, n, k) in shape.items():
    # older runs have no interface
    med = {x: st.median(t.get((name, x), [float("nan")])) for x in ("native", "tf32", "separate_prepared", "fused_prepared", "fused", "interface_prepared", "interface", "kernel", "pack_a")}
    flop, f = 2e-9*m*n*k, sorted(t[name, "fused_prepared"])
    least = min(st.median(by[name, "native", p])/st.median(by[name, "fused_prepared", p])
                for p in {q for a, _, q in by if a == name})
    print(f"| {name} | {med['native']:.4f} | {flop/med['native']:.1f} | {med['native']/med['tf32']:.2f}× | {med['native']/med['separate_prepared']:.2f}× | "
          f"**{med['native']/med['fused_prepared']:.2f}×** | {med['native']/med['interface_prepared']:.2f}× | {med['native']/med['fused']:.2f}× | {med['native']/med['interface']:.2f}× | {least:.2f}× | "
          f"{med['fused_prepared']:.4f} [{f[len(f)//10]:.4f}, {f[len(f)*9//10]:.4f}] | {6*flop/med['kernel']:.0f} | "
          f"{med['pack_a']/med['fused_prepared']:.0%} |")
