"""How evenly the SMs work: ncu_load.py REPORT.ncu-rep..."""
import glob, sys
sys.path[:0] = sorted(glob.glob("/opt/nvidia/nsight-compute/*/extras/python"), reverse=True)[:1]
import ncu_report
print(f"{'kernel':28s}{'blocks':>8s}{'threads':>8s}{'elapsed':>10s}{'SM active min':>14s}{'avg':>8s}{'max':>8s}{'fp64 busy% of elapsed':>23s}{'of active':>11s}{'max SM':>8s}")
for path in sys.argv[1:]:
    for r in ncu_report.load_report(path):
        for a in r:
            names = set(a.metric_names()); v = lambda m: a[m].value() if m in names else float("nan")
            el = v("sm__cycles_elapsed.avg") if "sm__cycles_elapsed.avg" in names else v("sm__cycles_elapsed.max")
            p = "sm__pipe_fp64_cycles_active."
            print(f"{a.name()[:28]:28s}{v('launch__grid_size'):8.0f}{v('launch__block_size'):8.0f}{el / 1e6:9.1f}M" +
                  "".join(f"{100 * v('sm__cycles_active.' + k) / el:{w}.1f}%" for k, w in (("min", 13), ("avg", 7), ("max", 7))) +
                  f"{v(p + 'avg.pct_of_peak_sustained_elapsed'):22.1f}%{v(p + 'avg.pct_of_peak_sustained_active'):10.1f}%{v(p + 'max.pct_of_peak_sustained_elapsed'):7.1f}%")
