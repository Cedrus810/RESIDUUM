#!/usr/bin/env python3
"""report.py results.csv: the two comparisons of run.sh as Markdown tables. Times: median of the
calls of all processes; faster or slower only if the [p10, p90] intervals do not overlap (as in
tools/report/bench_table.py). Errors: |C - AB| / |A||B| in units of u = 2^-53, the largest and the
root mean square of 16384 sampled elements."""
import collections, csv, re, statistics, sys
DISTS = ("uniform", "normal", "phi=2", "phi=4")
U = 2.0 ** -53
rows = collections.defaultdict(list)
for r in csv.DictReader(open(sys.argv[1], newline="")):
    rows[int(r["n"]), r["dist"], r["method"]].append(r)
class P:
    def __init__(s, rs):
        bad = [r["status"] for r in rs if r["status"] != "ok"]
        assert not bad, bad
        t = sorted(float(x) for r in rs for x in r["ms"].split())
        s.ms = statistics.median(t); s.lo, s.hi = (t[int(p * (len(t) - 1) + .5)] for p in (.1, .9))
        s.runs = len(rs)
        s.few, s.max, s.rms = (max(float(r[k]) for r in rs) / U for k in ("max_e_elem", "wide_e_elem", "wide_e_rms"))
        m = re.search(r"s=(\d+)", rs[0]["note"]); s.s = m and m[1]
def versus(us, them):
    return f"{them.ms / us.ms - 1:+.1%}" if us.hi < them.lo or them.hi < us.lo else "未分出"
g = lambda x: f"{x:.2g}" if x < 1e4 else f"{x:.1e}"
keys = [(n, d) for n in sorted({k[0] for k in rows}) for d in DISTS]
get = lambda n, d, m: P(rows[n, d, m])
print("## 第一场：同为 15 模，对 GEMMul8\n")
print("| N | 分布 | 我们 ms | GEMMul8 ms | 我们快多少 | 我们误差 最大 / 均方根 | GEMMul8 误差 | 原生误差 |\n|" + "---|" * 8)
for n, d in keys:
    a, b, c = (get(n, d, m) for m in ("residuum_fixed", "gemmul8_int8", "cublas_native"))
    print(f"| {n} | {d} | {a.ms:.3f} | {b.ms:.3f} | {versus(a, b)} | {g(a.max)} / {g(a.rms)} | {g(b.max)} / {g(b.rms)} | {g(c.max)} / {g(c.rms)} |")
print("\n## 第二场：误差不比原生大，对原生 FP64\n")
print("| N | 分布 | 我们 ms（模数） | 原生 ms | 原生 / 我们 | cuBLAS 模拟 ms | 对模拟 | 旧默认 ms（模数） | 对旧默认 | 我们误差 最大 / 均方根 | 原生误差 | 1024 个抽样的最大：我们 / 原生 |\n|" + "---|" * 12)
for n, d in keys:
    a, c, e, o = (get(n, d, m) for m in ("residuum", "cublas_native", "cublas_emulated", "residuum_proved"))
    print(f"| {n} | {d} | {a.ms:.3f}（{a.s}） | {c.ms:.2f} | **{c.ms / a.ms:.1f}×** | {e.ms:.3f} | {versus(a, e)} | {o.ms:.3f}（{o.s}） | {versus(a, o)} | {g(a.max)} / {g(a.rms)} | {g(c.max)} / {g(c.rms)} | {g(a.few)} / {g(c.few)} |")
print("\n进程数：", sorted({len(v) for v in rows.values()}))
