"""What the warps wait for and what they execute: ncu_mix.py REPORT.ncu-rep..."""
import collections, glob, re, sys
sys.path[:0] = sorted(glob.glob("/opt/nvidia/nsight-compute/*/extras/python"), reverse=True)[:1]
import ncu_report
def total(a, m):
    return a[m].value() if m in set(a.metric_names()) else None
def per_pc(a, m):
    x = a[m]; ids = x.correlation_ids()
    return {ids.as_uint64(i): x.as_double(i) for i in range(x.num_instances())}
def opcode(s):
    t = re.sub(r"^\s*(@!?U?P\w+\s+)?", "", s or "?").split()
    return t[0].rstrip(";") if t else "?"
def writes(s):
    t = re.sub(r"^\s*(@!?U?P\w+\s+)?", "", s or "").split(None, 1)
    m = re.match(r"R(\d+)\b", t[1]) if len(t) > 1 else None
    if not m: return set()
    r = int(m.group(1)); return {r, r + 1} if t[0].startswith("D") or ".64" in t[0] else {r}
for path in sys.argv[1:]:
    for r in ncu_report.load_report(path):
        for a in r:
            print(f"\n== {a.name()}")
            for m in ("gpu__time_duration.sum", "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed", "sm__cycles_active.avg", "smsp__inst_executed.sum", "smsp__inst_executed_pipe_fp64.sum",
                      "smsp__issue_active.avg.pct_of_peak_sustained_active", "sm__inst_issued.avg.pct_of_peak_sustained_active", "sm__warps_active.avg.pct_of_peak_sustained_active"):
                v = total(a, m)
                if v is not None: print(f"   {m} = {v:.6g}")
            names = set(a.metric_names())
            ex = per_pc(a, "inst_executed") if "inst_executed" in names else {}
            sasm = {pc: a.sass_by_pc(pc) for pc in ex}
            ops = collections.Counter()
            for pc, n in ex.items(): ops[opcode(sasm[pc]).split(".")[0]] += n
            t = sum(ops.values()) or 1
            print("   executed: " + ", ".join(f"{o} {100 * n / t:.1f}%" for o, n in ops.most_common(14)))
            fp = sum(n for o, n in ops.items() if re.match(r"D(FMA|ADD|MUL|SETP|MNMX)|RND$", o) and o != "RND")
            print(f"   FP64 arithmetic {100 * fp / t:.1f}% of warp instructions")
            ss = next((m for m in sorted(names) if re.fullmatch(r"smsp__pcsamp_warps_issue_stalled_short_scoreboard", m)), None)
            if not ss: print("   no per-PC stalls;", [m for m in names if "short_scoreboard" in m]); continue
            st = per_pc(a, ss); pcs = sorted(ex); at = {pc: i for i, pc in enumerate(pcs)}
            own, src = collections.Counter(), collections.Counter()
            for pc, n in st.items():
                if not n or pc not in at: continue
                own[opcode(sasm[pc]).split(".")[0]] += n
                used = {int(x) for x in re.findall(r"\bR(\d+)\b", sasm[pc].split(",", 1)[-1])}
                used |= {u + 1 for u in used}
                who = "?"
                for j in range(at[pc] - 1, max(-1, at[pc] - 200), -1):   # nearest earlier writer of a source register
                    s = sasm[pcs[j]]; o = opcode(s).split(".")[0]
                    if writes(s) & used and re.match(r"D(FMA|ADD|MUL)|LD|MUFU|S2R|ATOM|TEX|F2|I2", o): who = o; break
                src[who] += n
            q = sum(own.values()) or 1
            print("   short_scoreboard at:  " + ", ".join(f"{o} {100 * n / q:.0f}%" for o, n in own.most_common(6)))
            print("   nearest producer:     " + ", ".join(f"{o} {100 * n / q:.0f}%" for o, n in src.most_common(6)))
