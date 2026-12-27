#!/usr/bin/env python3
"""G4 table from raw/gemmul8_*.csv: ours against the fastest GEMMul8 setting whose sampled
errors are not worse than ours (max |error|/|A||B| equal to 0.1 %, max ULP within 10 %)."""
import csv
import pathlib
import statistics

raw = pathlib.Path(__file__).parent / "raw"
print("| 分布 | N | 我们 ms（s） | ULP | cuBLAS 模拟 ms | ULP | GEMMul8 同精度 ms | 设置 | ULP | 对模拟 | 对 GEMMul8 |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
for dist in ("uniform", "normal", "phi=2", "phi=4"):
    for n in (2048, 4096, 8192):
        rows = [r for r in csv.DictReader(open(raw / f"gemmul8_{n}.csv")) if r["dist"] == dist]
        for r in rows:
            r["t"], r["u"], r["e"] = (float(r[k]) for k in ("ms_median", "max_ulp", "max_e_elem"))
        ours, emu = (next(r for r in rows if r["method"] == m) for m in ("residuum", "cublas_emulated"))
        g8 = min((r for r in rows if r["method"].startswith("gemmul8")
                  and r["u"] <= 1.1 * ours["u"] and r["e"] <= 1.001 * ours["e"]), key=lambda r: r["t"])
        name = f"{g8['method'][8:].upper()} {g8['moduli']} 模 {'fast' if g8['fast'] == '1' else 'accurate'}"
        print(f"| {dist} | {n} | {ours['t']:.2f}（{ours['moduli']}） | {ours['u']:.2f} | {emu['t']:.2f} | "
              f"{emu['u']:.2f} | {g8['t']:.2f} | {name} | {g8['u']:.2f} | {emu['t'] / ours['t'] - 1:+.0%} | "
              f"{g8['t'] / ours['t'] - 1:+.0%} |")
