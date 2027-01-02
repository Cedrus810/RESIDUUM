#!/usr/bin/env python3
"""Tables from the CSV of benchmarks/gemm/bench_protocol.cu, by docs/bench_protocol.md:
the calls of all processes together, median / p10 / p90, faster or slower only if the
[p10, p90] intervals do not overlap.

    bench_table.py results.csv [--complex]      --complex: ZGEMM, 8 n^3 operations
"""
import collections
import csv
import statistics
import sys

DISTS = ("uniform", "normal", "phi=2", "phi=4")


def quantile(sorted_ms, p):
    """Nearest rank, as in bench_contract.cu."""
    return sorted_ms[int(p * (len(sorted_ms) - 1) + 0.5)]


class Point:
    """One setting on one problem, all processes."""

    def __init__(self, rows):
        first = rows[0]
        self.method, self.moduli, self.fast = first["method"], int(first["moduli"]), first["fast"] == "1"
        self.failures = [r["status"] for r in rows if r["status"] != "ok"]
        good = [r for r in rows if r["status"] == "ok"]
        self.processes = len(good)
        self.ok = bool(good) and not self.failures
        if not good:
            return
        ms = [[float(t) for t in r["ms"].split()] for r in good]
        every = sorted(t for one in ms for t in one)
        self.median = statistics.median(every)
        self.p10, self.p90 = quantile(every, 0.1), quantile(every, 0.9)
        self.by_process = [statistics.median(one) for one in ms]
        self.ratio, self.ulp, self.elem = (max(float(r[k]) for r in good)
                                           for k in ("contract_ratio", "max_ulp", "max_e_elem"))
        self.workspace = max(int(r["workspace_bytes"]) for r in good)
        self.notes = sorted({r["note"] for r in good})

    @property
    def keeps_contract(self):
        return self.ok and self.ratio <= 1

    def name(self):
        if not self.method.startswith("gemmul8"):
            return self.method
        return f"{self.method[8:].upper()} {self.moduli} 模 {'fast' if self.fast else 'accurate'}"


def load(path, complex_=False):
    other = "d" if complex_ else "z"  # files from before 2026-12-29 have no type
    groups = collections.defaultdict(list)
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r.get("type") == other:
                continue
            groups[r["dist"], int(r["n"]), r["method"], r["moduli"], r["fast"]].append(r)
    points = collections.defaultdict(list)
    for (dist, n, *_), rows in groups.items():
        points[dist, n].append(Point(rows))
    return points


def verdict(ours, other):
    """How much faster we are, or that the measurement cannot tell."""
    if ours.p90 < other.p10 or other.p90 < ours.p10:
        return f"{other.median / ours.median - 1:+.1%}"
    return "未分出胜负"


def fastest(points, qualifies):
    return min((p for p in points if p.method.startswith("gemmul8") and p.ok and qualifies(p)),
               key=lambda p: p.median, default=None)


def cell(p):
    if p is None:
        return "无"
    if not p.ok:
        return "失败：" + "；".join(p.failures)
    return f"{p.median:.3f} [{p.p10:.3f}, {p.p90:.3f}]"


def keeps(p):
    if p is None or not p.ok:
        return "—"
    if p.keeps_contract:
        return f"{p.ratio:.3g}"
    s = f"{p.ratio:.3g}"
    if s == "1":
        s = f"{p.ratio:.6g}"
    if s == "1":
        s = ">1"
    return f"{s}（不满足）"


def rows_for(points, fixed=15):
    """The rows of section 1 of the protocol, for one problem."""
    def one(method, **want):
        return next((p for p in points if p.method == method
                     and all(getattr(p, k) == v for k, v in want.items())), None)
    ours = one("residuum")
    yield "RESIDUUM", ours
    yield "cuBLAS 原生", one("cublas_native")
    yield "cuBLAS 模拟", one("cublas_emulated")
    yield "GEMMul8 事后最优，满足契约界", fastest(points, lambda p: p.keeps_contract)
    if ours is not None and ours.ok: # the rule of the M2 and M3 tables (g4.py)
        yield "GEMMul8 事后最优，不比我们实际误差差", fastest(
            points, lambda p: p.ulp <= 1.1 * ours.ulp and p.elem <= 1.001 * ours.elem)
    # The more accurate one of the two settings that its README recommends.
    yield f"GEMMul8 固定 INT8 {fixed} 模 fast", one("gemmul8_int8", moduli=fixed, fast=True)
    if one("residuum_4m"):
        yield "RESIDUUM 只用 4M", one("residuum_4m")


def table(points, complex_=False):
    out = ["| 分布 | N | 方法 | 设置 | ms，中位数 [p10, p90] | 各进程中位数 | TFLOP/s | 契约比值 | 最大 ULP "
           "| 工作区 GiB | 我们快多少 |", "|" + "---|" * 11]
    order = lambda key: (DISTS.index(key[0]) if key[0] in DISTS else len(DISTS), key[1])
    for dist, n in sorted(points, key=order):
        rows = list(rows_for(points[dist, n], 16 if complex_ else 15))
        ours = rows[0][1]
        for label, p in rows:
            good = p is not None and p.ok
            faster = verdict(ours, p) if good and p is not ours and ours is not None and ours.ok else "—"
            setting = "—" if p is None else "；".join([p.name()] + [x for x in getattr(p, "notes", []) if x])
            cells = [dist, n, label, setting, cell(p)]
            if good:
                cells += [" / ".join(f"{m:.3f}" for m in p.by_process), f"{(8e-9 if complex_ else 2e-9) * n**3 / p.median:.2f}",
                          keeps(p), f"{p.ulp:.3g}", f"{p.workspace / 2**30:.2f}", faster]
            else:
                cells += ["—"] * 6
            out.append("| " + " | ".join(map(str, cells)) + " |")
    return "\n".join(out)


if __name__ == "__main__":
    z = "--complex" in sys.argv[2:]
    print(table(load(sys.argv[1], z), z))
