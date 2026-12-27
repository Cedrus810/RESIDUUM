#!/usr/bin/env python3
"""kernels.py FILE.sqlite SECONDS [SECONDS...]: the last parts of a run, given by their lengths from
the end backwards: time with a kernel running, and the kernels by name."""
import collections
import sqlite3
import sys

c = sqlite3.connect(sys.argv[1])
S = dict(c.execute("select id,value from StringIds"))
K = c.execute("select start,end,shortName,demangledName from CUPTI_ACTIVITY_KIND_KERNEL order by start").fetchall()
hi = max(k[1] for k in K)
for sec in map(float, sys.argv[2:]):
    lo = hi - sec * 1e9
    busy, e, q = 0, lo, collections.defaultdict(lambda: [0, 0])
    for a, b, s, d in K:
        if b <= lo or a >= hi:
            continue
        busy += max(0, b - max(a, e))
        e = max(e, b)
        d = S[d]
        n = "RESIDUUM" if "residuum" in d else d[d.find("d884"):][:22] if "d884" in d else S[s][:40]
        q[n][0] += (b - a) / 1e6
        q[n][1] += 1
    print(f"== {sec:.2f} s, a kernel runs {busy / 1e9:.2f} s")
    for n, v in sorted(q.items(), key=lambda x: -x[1][0])[:16]:
        print(f"  {v[0]:8.0f} ms {100 * v[0] / sec / 1e3:5.1f}% {v[1]:6d}  {n}")
    hi = min(lo, max([k[1] for k in K if k[1] <= lo], default=lo))
