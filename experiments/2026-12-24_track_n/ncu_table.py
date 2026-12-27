"""One line per profiled launch: ncu_table.py REPORT.ncu-rep..."""
import glob, sys
sys.path[:0] = sorted(glob.glob("/opt/nvidia/nsight-compute/*/extras/python"), reverse=True)[:1]
import ncu_report
PEAK = ".avg.pct_of_peak_sustained_"
WANT = [("ms", "gpu__time_duration.sum"), ("fp64 busy%", "sm__pipe_fp64_cycles_active" + PEAK + "active"),
        ("fp64 inst%", "sm__inst_executed_pipe_fp64" + PEAK + "active"), ("dram%", "gpu__dram_throughput" + PEAK + "elapsed"),
        ("regs", "launch__registers_per_thread"), ("spill local", "sass__inst_executed_register_spilling_mem_local")]
print(f"{'kernel':28s}" + "".join(f"{h:>13s}" for h, _ in WANT) + "  stalls (share of sampled warps, top 4)")
for path in sys.argv[1:]:
    ctx = ncu_report.load_report(path)
    for r in ctx:
        for a in r:
            names = set(a.metric_names())
            cells = []
            for head, m in WANT:
                x = a[m].value() if m in names else None
                x = x / 1e6 if head == "ms" and x is not None else x
                cells.append(f"{'-' if x is None else f'{x:.1f}':>13s}")
            head = "smsp__pcsamp_warps_issue_stalled_"
            s = {m[len(head):]: a[m].value() for m in names if m.startswith(head) and not m.endswith("_not_issued")}
            total = sum(s.values()) or 1
            top = sorted(s.items(), key=lambda kv: -kv[1])[:4]
            print(f"{a.name()[:28]:28s}" + "".join(cells) + "  " + ", ".join(f"{k} {100 * v / total:.0f}%" for k, v in top))
