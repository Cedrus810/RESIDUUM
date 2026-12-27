#!/usr/bin/env python3
"""Table of one program under several methods (benchmarks/run_protocol.sh app), by
docs/bench_protocol.md section 4.

    app_table.py DIR [energy tolerance]      default 1e-10 Ha, conv_tol of df_scf.py

Reads DIR/<round>_<method>.log, lines such as
    second: SCF E = -1216.869949766121 Ha, 11 cycles, 6.42 s
"first" lines warm up and are not used. The reference energy is the median of the native runs.
"""
import collections
import json
import pathlib
import re
import statistics
import sys

from bench_table import quantile

LINE = re.compile(r"^second: (.+?) = (\S+) Ha,(?: (\d+) cycles,)? (\S+) s$")
STATUS = re.compile(r"^status rc=(-?\d+) peak_mib=(\d+)$")


class Run:
    def __init__(self, text):
        self.values, self.rc, self.peak = {}, None, 0
        for l in text.splitlines():
            if m := LINE.match(l):
                self.values[m[1]] = (float(m[2]), int(m[3]) if m[3] else None, float(m[4]))
            elif m := STATUS.match(l):
                self.rc, self.peak = int(m[1]), int(m[2])


def load(directory):
    runs = collections.defaultdict(list)
    for f in sorted(pathlib.Path(directory).glob("*_*.log")):
        run = Run(f.read_text(errors="replace"))
        if run.rc is not None: # else: still running, or interrupted
            runs[f.stem.split("_", 1)[1]].append(run)
    return runs


def interval(seconds):
    s = sorted(seconds)
    return statistics.median(s), quantile(s, .1), quantile(s, .9)


def table(runs, tolerance=1e-10):
    native = {m: r for m, r in runs.items() if m.startswith("native")}
    quantities = list(dict.fromkeys(q for rs in runs.values() for r in rs for q in r.values))
    out = ["| 量 | 方法 | 完成 | 秒，中位数 [p10, p90] | 比最快的原生 | 能量差最大 Ha | 迭代 | 显存峰值 GiB |",
           "|" + "---|" * 8]
    for q in quantities:
        def seconds(rs):
            return [r.values[q][2] for r in rs if r.rc == 0 and q in r.values]
        energies = [r.values[q][0] for rs in native.values() for r in rs if r.rc == 0 and q in r.values]
        reference = statistics.median(energies) if energies else None
        cycles = {r.values[q][1] for rs in native.values() for r in rs if q in r.values}
        fastest = min((m for m, rs in native.items() if seconds(rs)),
                      key=lambda m: interval(seconds(native[m])), default=None)
        base = interval(seconds(native[fastest])) if fastest else None
        for m, rs in runs.items():
            good = [r for r in rs if r.rc == 0 and q in r.values]
            done = f"{len(good)}/{len(rs)}"
            if not good:
                out.append(f"| {q} | {m} | {done}，rc={sorted({r.rc for r in rs})} |" + " — |" * 5)
                continue
            mine = interval(seconds(rs))
            speed = "—"
            if m.startswith("residuum-times"):
                speed = "不比（每次等 GPU）"
            elif base and m != fastest:
                apart = mine[2] < base[1] or base[2] < mine[1]
                speed = f"{base[0] / mine[0]:.2f}×" if apart else "未分出胜负"
            off = max((abs(r.values[q][0] - reference) for r in good), default=0) if energies else None
            energy = "—" if off is None else f"{off:.1e}" + ("（**变差**）" if off > tolerance else "")
            steps = {r.values[q][1] for r in good} - {None}
            text = "、".join(map(str, sorted(steps))) or "—"
            if steps and cycles and not steps <= cycles:
                text += "（与原生不同）"
            out.append(f"| {q} | {m} | {done} | {mine[0]:.2f} [{mine[1]:.2f}, {mine[2]:.2f}] | {speed} "
                       f"| {energy} | {text} | {max(r.peak for r in good) / 1024:.1f} |")
    return "\n".join(out)


def calls(path):
    """What the interposer decided, from its log of one run."""
    moduli, native, repaired = collections.Counter(), collections.Counter(), 0
    ms, stages = collections.Counter(), collections.Counter()
    for l in pathlib.Path(path).read_text().splitlines():
        c = json.loads(l)
        if "ms" in c: # RESIDUUM_INTERPOSE_TIMES=1
            ms["模拟" if c["path"] == "emulated" else c["why"] or c["path"]] += c["ms"]["total"]
            if c["path"] == "emulated":
                stages.update({s: t for s, t in c["ms"].items() if s != "total"})
        if c["path"] == "emulated":
            moduli[c["moduli"]] += 1
            repaired += c["repaired"] > 0
        else:
            native[c["why"] or c["path"]] += 1
    out = [f"模数分布：" + "，".join(f"{s} 模 {n} 次" for s, n in sorted(moduli.items())),
           f"修补过元素的调用：{repaired} 次",
           "走原生：" + ("，".join(f"{w} {n} 次" for w, n in native.most_common()) or "0 次")]
    if ms:
        def shares(x, whole):
            return "，".join(f"{k} {t / 1e3:.2f} 秒（{t / whole:.0%}）" for k, t in x.most_common() if t)
        out.append("GPU 时间：" + shares(ms, sum(ms.values())))
        if stages:
            out.append("模拟的各阶段：" + shares(stages, ms["模拟"]))
    return "\n".join("- " + l for l in out)


if __name__ == "__main__":
    print(table(load(sys.argv[1]), float(sys.argv[2]) if len(sys.argv) > 2 else 1e-10))
    for log in sorted(pathlib.Path(sys.argv[1]).glob("0_residuum*.jsonl")):
        print(f"\n{log.stem}，第一轮的全部调用（含预热的那一遍）：\n\n{calls(log)}")
