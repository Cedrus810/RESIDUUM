"""families.py FILE.sqlite GRAD SCF: kernel time by family in the last gradient and the SCF before it."""
import collections, re, sqlite3, sys
c = sqlite3.connect(sys.argv[1])
S = dict(c.execute("select id,value from StringIds"))
K = [(a, b, S[s]) for a, b, s in c.execute("select start,end,shortName from CUPTI_ACTIVITY_KIND_KERNEL order by start")]
fam = [("K, unrolled (df64)", r"rys_k_\d"), ("K, general", r"rys_k_kernel"), ("J, general", r"md_j_1dm_kernel"), ("J, unrolled", r"md_j_\d"),
       ("gradient, general", r"rys_ejk_ip1_kernel"), ("gradient, unrolled", r"rys_ejk_ip1_\d"), ("matrix products", r"d884gemm|nvjet|gemm")]
hi = max(k[1] for k in K)
for name, sec in (("gradient", float(sys.argv[2])), ("SCF", float(sys.argv[3]))):
    lo = hi - sec * 1e9; q = collections.Counter(); n = collections.Counter()
    for a, b, s in K:
        if b > lo and a < hi:
            f = next((f for f, r in fam if re.search(r, s)), "other"); q[f] += (min(b, hi) - max(a, lo)) / 1e9; n[f] += 1
    print(f"== {name} {sec} s, kernels {sum(q.values()):.2f} s")
    for f, t in q.most_common(): print(f"  {t:7.2f} s {100 * t / sec:5.1f}% {n[f]:6d}  {f}")
    hi = lo
