"""Time-weighted load of the SMs over many launches: ncu_survey.py REPORT.ncu-rep..."""
import collections, glob, sys
sys.path[:0] = sorted(glob.glob("/opt/nvidia/nsight-compute/*/extras/python"), reverse=True)[:1]
import ncu_report
d = collections.defaultdict(lambda: [0, 0.0, 0.0, 0.0, 0.0])
for path in sys.argv[1:]:
    for r in ncu_report.load_report(path):
        for a in r:
            ms = a["gpu__time_duration.sum"].value() / 1e6
            active = a["sm__cycles_active.avg"].value() / a["sm__cycles_elapsed.max"].value()
            fp = "sm__pipe_fp64_cycles_active.avg.pct_of_peak_sustained_"
            x = d[a.name()]
            for i, y in enumerate((1, ms, ms * active, ms * a[fp + "elapsed"].value(), ms * active * a[fp + "active"].value())): x[i] += y
rows = sorted(d.items(), key=lambda kv: -kv[1][1])
rows.append(("all", [sum(v[i] for _, v in rows) for i in range(5)]))
print(f"{'kernel':30s}{'launches':>9s}{'ms':>10s}{'SMs working':>13s}{'fp64 busy, device':>19s}{'fp64 busy, working SMs':>24s}")
for n, (c, ms, act, el, busy) in rows:
    print(f"{n[:29]:30s}{c:9d}{ms:10.0f}{100 * act / ms:12.1f}%{el / ms:18.1f}%{busy / act if act else 0:23.1f}%")
