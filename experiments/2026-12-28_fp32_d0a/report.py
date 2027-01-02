"""Tables of one D0a run: python3 report.py RAWDIR [OPS_PER_MMA]"""
import csv
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

raw = Path(sys.argv[1])
OPS = float(sys.argv[2]) if len(sys.argv) > 2 else 2*16*8*32
rows = defaultdict(dict)
for r in csv.DictReader((raw/"increment.csv").open()):
    key = tuple(r[k] for k in "stage src blocks chains role d period part".split())
    key += (r.get("on", "1"),)
    r["P"] = float(r["ffma"])*64/float(r["ms"])/1e9      # TFLOP/s, 32 lanes times two
    r["Q"] = float(r["mma"])*OPS/float(r["ms"])/1e9      # TOPS
    rows[key][int(r["round"])] = r

rows = dict(sorted(rows.items(), key=lambda kv: (
    kv[0][0], int(kv[0][1]), int(kv[0][2]), int(kv[0][3]), kv[0][4], int(kv[0][5])/int(kv[0][6]), kv[0][8])))


def q(xs):
    d = st.quantiles(xs, n=10, method="inclusive")
    return st.median(xs), d[0], d[8]


def col(key, name):
    return q([float(r[name]) for r in rows[key].values()])


switched = any(k[8] == "0" for k in rows)
if any(k[0] == "sweep" for k in rows):
    print("## FP32 alone, TFLOP/s (median, p10-p90)\n")
    print("| sources | blocks/SM | chains | registers | P | busiest SM |\n|---:|---:|---:|---:|---:|---:|")
for k in rows:
    if k[0] == "sweep":
        one = next(iter(rows[k].values()))
        print("| {} | {} | {} | {} | {:.1f} ({:.1f}-{:.1f}) | {} |".format(
            k[1], k[2], k[3], one["regs"], *col(k, "P"), one["busiest"]))

pure = {k[2]: col(k, "Q")[0] for k in rows if k[4] == "pure"}
Q0 = max(pure.values())
print(f"\n## MMAs inside every FP32 warp. Q0 = {Q0:.1f} TOPS alone {pure}\n")
print(("P0 is the same machine code with its MMAs switched off, round by round. " if switched else
       "P/P0 is taken round by round against FP32 alone with the same sources and blocks. ")+
      "r* = Q/(P0-P); P+Q/r is the ideal for r INT8 operations per FP32 operation.\n")
print("| sources | blocks/SM | MMA share | P0 | P | P/P0 % (p10-p90) | Q | P/P0+Q/Q0 | r* | gain r=5 % | gain r=6 % |")
print("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
for k in rows:
    if k[0] != "mix" or k[4] in ("none", "pure"):
        continue
    if k[8] == "0":
        continue
    # The same machine code with its MMAs switched off, or in the first run the plain FP32 kernel.
    base = rows[(*k[:8], "0") if switched else (*k[:4], "none", "0", "1", "0", "1")]
    keep = q([100*r["P"]/base[n]["P"] for n, r in rows[k].items()])
    P0 = st.median(r["P"] for r in base.values())
    P, Q = col(k, "P")[0], col(k, "Q")[0]
    share = "empty" if k[4] == "empty" else f"{100*int(k[5])/(20*int(k[6])):g} %"
    even = f"{Q/(P0-P):.1f}" if P < P0 else "-"
    print(f"| {k[1]} | {k[2]} | {share} | {P0:.2f} | {P:.2f} | {keep[0]:.2f} ({keep[1]:.2f}-{keep[2]:.2f}) | {Q:.1f} "
          f"| {P/P0+Q/Q0:.3f} | {even} | {100*((P+Q/5)/P0-1):.1f} | {100*((P+Q/6)/P0-1):.1f} |")

if any(k[0] == "split" for k in rows):
  print("\n## Warps split by role. overlap = (Ta+Tb-Tmix)/min(Ta,Tb)\n")
  print("| split | sources | blocks/SM | Ta ms | Tb ms | Tmix ms | overlap | P | Q | cycles FP32 / MMA |")
  print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
for k in rows:
    if k[0] == "split" and k[7] == "0":
        a, b, m = (col((*k[:7], p, k[8]), "ms")[0] for p in "120")
        print(f"| {k[4]} | {k[1]} | {k[2]} | {a:.2f} | {b:.2f} | {m:.2f} | {(a+b-m)/min(a,b):.3f} "
              f"| {col(k,'P')[0]:.1f} | {col(k,'Q')[0]:.1f} "
              f"| {col(k,'fp_cycles')[0]:.3g} / {col(k,'mma_cycles')[0]:.3g} |")

if (raw/"sgemm.csv").exists():
    print("\n## Native SGEMM\n\n| case | us per call | TFLOP/s (p10-p90) |\n|---|---:|---:|")
    cases = defaultdict(list)
    for r in csv.DictReader((raw/"sgemm.csv").open()):
        cases[r["case"]].append((1e3*float(r["ms"])/int(r["repeat"]),
                                 float(r["flop"])/float(r["ms"])/1e9))
    for name, v in cases.items():
        print("| {} | {:.1f} | {:.1f} ({:.1f}-{:.1f}) |".format(
            name, st.median(t for t, _ in v), *q([f for _, f in v])))

if switched:
    print("\n## Per SM and clock, from the first start to the last stop on that SM\n")
    print("| sources | blocks/SM | MMA share | FFMA/clk, off | on | on/off % | clk per MMA |")
    print("|---:|---:|---:|---:|---:|---:|---:|")

    def rate(k, what, sms=170):
        return st.median(float(r[what])/sms/float(r["sm_cycles"]) for r in rows[k].values())
    for k in rows:
        if k[0] == "mix" and k[4] == "same" and k[8] == "1":
            a, b, m = rate((*k[:8], "0"), "ffma"), rate(k, "ffma"), rate(k, "mma")
            print(f"| {k[1]} | {k[2]} | {100*int(k[5])/(20*int(k[6])):g} % | {a:.3f} | {b:.3f} "
                  f"| {100*b/a:.2f} | {1/m:.2f} |")

if (raw/"smi.csv").exists():
    print("\n## Telemetry during the increment run\n")
    start, stop = (f(float(r["time"]) for v in rows.values() for r in v.values()) for f in (min, max))
    import datetime as dt
    smi = []
    for line in (raw/"smi.csv").read_text().splitlines():
        p = [x.strip() for x in line.split(",")]
        try:
            t = dt.datetime.strptime(p[0], "%Y/%m/%d %H:%M:%S.%f").timestamp()
            smi.append((t, *map(float, p[1:4])))
        except (ValueError, IndexError):
            continue
    smi = [s for s in smi if start <= s[0] <= stop]
    if len(smi) > 1:
        for name, i in (("SM clock MHz", 1), ("power W", 2), ("temperature C", 3)):
            print("- {}: median {:.0f}, p10 {:.0f}, p90 {:.0f}".format(name, *q([s[i] for s in smi])))
