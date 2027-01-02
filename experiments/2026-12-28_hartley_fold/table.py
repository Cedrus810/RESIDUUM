"""Median times of bench_hartley: python3 table.py FILE.csv ..."""
import csv
import statistics as st
import sys
from collections import defaultdict
t = defaultdict(lambda: defaultdict(list))
for f in sys.argv[1:]:
    for r in csv.DictReader(open(f)):
        t[int(r["mesh"]), int(r["modes"])][r["way"]].append(float(r["us"]))
print("| mesh | modes | way | us (p10-p90) | cuBLAS / this | cuFFT / this |\n|---:|---:|---|---:|---:|---:|")
for (n, m), ways in sorted(t.items()):
    for w, v in ways.items():
        ways[w] = sorted(v)
    first = "cublas cufft folded loop lines fold3".split()
    for w in sorted(ways, key=lambda w: ("/" in w, first.index(w.split("/")[0]), "x y z y' x'".split().index(w.split("/")[1]) if "/" in w else 0)):
        v = ways[w]
        q = st.quantiles(v, n=10, method="inclusive")
        ratio = ["" if "/" in w else f"{st.median(ways[b])/st.median(v):.2f}" for b in ("cublas", "cufft")]
        print(f"| {n}^3 | {m} | {w} | {st.median(v):.1f} ({q[0]:.1f}-{q[8]:.1f}) | {ratio[0]} | {ratio[1]} |")
