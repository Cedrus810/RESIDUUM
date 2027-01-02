#!/usr/bin/env python3
"""Analyze D2 FP32 cost budget CSV and produce a Markdown report.

Computes per shape:
  - Median ms (and p10-p90) for every stage
  - Native FP32 TFLOP/s, single-pass TF32 TFLOP/s, single INT8 TOPS
  - Remaining budget for 1.10x target: T32/1.10 - 6*T8 and T32/1.10 - T8_6x
  - Unfused 6-mul prepared & L=1,10,100 total times and break-even L*
  - Fused upper bound (eliminating P0/P1/P2 writeback + merge): pack_A + 6*T8
  - D0a hybrid overlap check (using D0a batch-3 20% insertion: FP32 95.4% + INT8 120.5 TOPS)
  - Workspace memory (MiB) for slices + 3 int32 level buffers
"""
import csv
import math
import statistics
import sys
from collections import defaultdict


# D0a third-batch steady-state wall-clock reference (RTX 5090, 3-src FFMA, 20% insertion):
# FP32 retains 95.4% (79.0 -> 75.3 TFLOP/s), INT8 delivers 120.5 TOPS (= 20.08 FP32-eq at r=6).
D0A_FP32_RETAIN = 0.954
D0A_INT8_TOPS = 120.5
D0A_R = 6.0


def percentile(vals, p):
    s = sorted(vals)
    if not s:
        return float("nan")
    k = (len(s) - 1) * p
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return s[int(k)]
    return s[f] * (c - k) + s[c] * (k - f)


def load_csv(path):
    rows = defaultdict(list)
    meta = {}
    cublas = None
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            cublas = r["cublas"]
            key = r["name"]
            meta[key] = (r["source"], r["op"], int(r["M"]), int(r["N"]), int(r["K"]))
            rows[(key, r["stage"])].append(float(r["ms"]))
    return cublas, meta, rows


def fmt_us(ms):
    if ms < 1.0:
        return f"{ms * 1000:.1f} µs"
    return f"{ms:.3f} ms"


def main():
    if len(sys.argv) < 2:
        sys.exit("usage: report.py budget.csv")
    cublas, meta, rows = load_csv(sys.argv[1])

    print(f"# D2 · FP32 成本预算报告（cuBLAS {cublas}）\n")
    print("所有耗时为各轮中位数；目标加速比按 D2 取 **1.10×**（`budget = T32/1.10 - 6*T8`）。\n")

    # Table 1: Raw stage timings & throughput
    print("## 1. 各阶段耗时与吞吐\n")
    print("| 形状 | 来源 | op | T32 (FP32) | FP32 TFLOP/s | TF32 | T8 (1×) | INT8 TOPS | 6×INT8 | pack_A | pack_B | merge | e2e_prep |")
    print("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

    order = list(meta.keys())
    med = {}
    for name in order:
        source, op, M, N, K = meta[name]
        flop = 2.0 * M * N * K
        stages = {}
        for st in ("fp32_native", "tf32_single", "pack_A", "pack_B", "int8_1x", "int8_6x", "merge", "e2e_prepared"):
            vals = rows.get((name, st), [])
            stages[st] = statistics.median(vals) if vals else float("nan")
        med[name] = stages

        t32 = stages["fp32_native"]
        tf32 = stages["tf32_single"]
        t8 = stages["int8_1x"]
        t8_6 = stages["int8_6x"]
        pa = stages["pack_A"]
        pb = stages["pack_B"]
        mg = stages["merge"]
        e2e = stages["e2e_prepared"]

        fp32_tf = flop / (t32 * 1e9) if t32 > 0 else 0.0
        int8_tops = flop / (t8 * 1e9) if t8 > 0 else 0.0

        print(
            f"| {name} | {source} | {op} | {fmt_us(t32)} | {fp32_tf:.1f} | {fmt_us(tf32)} "
            f"| {fmt_us(t8)} | {int8_tops:.1f} | {fmt_us(t8_6)} | {fmt_us(pa)} | {fmt_us(pb)} "
            f"| {fmt_us(mg)} | {fmt_us(e2e)} |"
        )

    # Table 2: Budget, reuse L, fused ceiling, workspace, D0a hybrid check
    print("\n## 2. 1.10× 剩余预算、权重复用与融合上限\n")
    print("| 形状 | 剩余预算 (T32/1.1−6·T8) | 剩余预算 (T32/1.1−T8_6x) | 未融合 L=1 | 未融合 L=10 | 未融合 L=∞ (e2e) | 盈亏点 L* | 融合上限 (pack_A+6·T8) | 融合加速上限 | 工作区 MiB | 结论 |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")

    candidates = []
    for name in order:
        source, op, M, N, K = meta[name]
        st = med[name]
        t32 = st["fp32_native"]
        t8 = st["int8_1x"]
        t8_6 = st["int8_6x"]
        pa = st["pack_A"]
        pb = st["pack_B"]
        mg = st["merge"]
        e2e = st["e2e_prepared"]

        rem_ideal = t32 / 1.10 - 6.0 * t8
        rem_6x = t32 / 1.10 - t8_6

        # Unfused total with weight reuse L: pb/L + e2e
        # (e2e already measures pack_A + int8_6x + merge)
        tot_1 = pb + e2e
        tot_10 = pb / 10.0 + e2e
        tot_inf = e2e

        sp_1 = t32 / tot_1
        sp_10 = t32 / tot_10
        sp_inf = t32 / tot_inf

        if e2e < t32:
            l_star = math.ceil(pb / (t32 - e2e))
            l_star_s = str(l_star)
        else:
            l_star_s = "∞"

        fused_lb = pa + 6.0 * t8
        fused_sp = t32 / fused_lb

        # Workspace: 3*(M*K + N*K) bytes int8 + 3*(M*N)*4 bytes int32
        ws_mib = (3 * (M * K + N * K) + 12 * M * N) / (1024.0 * 1024.0)

        if sp_inf >= 1.10:
            verdict = "未融合已达标"
            candidates.append(name)
        elif fused_sp >= 1.10 and rem_ideal > 0:
            verdict = "融合后候选"
            candidates.append(name)
        elif rem_ideal > 0:
            verdict = "pack_A 吃掉预算"
        else:
            verdict = "纯替代预算为负（看混跑）"

        print(
            f"| {name} | {fmt_us(rem_ideal)} | {fmt_us(rem_6x)} "
            f"| {sp_1:.2f}× | {sp_10:.2f}× | {sp_inf:.2f}× | {l_star_s} "
            f"| {fmt_us(fused_lb)} | {fused_sp:.2f}× | {ws_mib:.1f} | {verdict} |"
        )

    # Table 3: D0a hybrid overlap check for shapes where pure replacement has negative budget
    print("\n## 3. D0a 混跑分担复核（同 warp 20% 插入估算）\n")
    print("按 D0a 第三批稳态墙钟（FP32 保留 95.4%，INT8 并发 120.5 TOPS，按 r=6 折算 20.1 TFLOP/s 等效）：\n")
    print("| 形状 | 实测 FP32 TFLOP/s | 实测 INT8 TOPS | 纯替代等效 (INT8/6) | 混跑理想等效 | 混跑相对原生上限 |")
    print("|---|---:|---:|---:|---:|---:|")
    for name in order:
        source, op, M, N, K = meta[name]
        flop = 2.0 * M * N * K
        t32 = med[name]["fp32_native"]
        t8 = med[name]["int8_1x"]
        fp32_tf = flop / (t32 * 1e9)
        int8_tops = flop / (t8 * 1e9)
        # Scale D0a's 120.5 TOPS (out of 944 TOPS peak = 12.8%) by this shape's INT8 efficiency
        eff_int8_concurrent = int8_tops * (D0A_INT8_TOPS / 944.0)
        hybrid_tf = fp32_tf * D0A_FP32_RETAIN + eff_int8_concurrent / D0A_R
        print(
            f"| {name} | {fp32_tf:.1f} | {int8_tops:.1f} | {int8_tops / D0A_R:.1f} "
            f"| {hybrid_tf:.1f} | {hybrid_tf / fp32_tf:.2f}× |"
        )

    print(f"\n候选形状（纯替代融合上限 ≥ 1.10×）：{', '.join(candidates) if candidates else '无'}")


if __name__ == "__main__":
    main()
