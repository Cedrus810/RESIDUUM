"""Reader-facing C2 report. Arithmetic is kept in ceilings.py."""
from collections import Counter


def render(data,grid,ks):
    main=[r for r in grid if (r['q'],r['f'])==(56,8)]
    groups={k:[r for r in main if r['K']==k] for k in ks}
    lookup={(r['node'],r['K']):r for r in main}
    statuses=Counter(row['status'] for row in data.values())
    native=lookup['Native',64]['rate']
    bw=[float(data['mem_'+op,'base']['median']) for op in ('read','write','copy')]
    lines=['# C2 · RTX 5090 后端算术上限初稿',
           '', '**建议保留 ModularInt8 主线，切片先验证 SliceInt8，再比较 FP16、BF16 与 MXFP8。** '
           '此处只估计运算次数与吞吐上限。还没有端到端 DGEMM 数据，未证明各路线达到相同精度。本稿供验收与排期讨论。',
           '', '## 1. 数据核对',
           '', '以 [C0 正式记录](../2026-12-16_c0_fulda/results.csv) 为输入，带宽三项替换为 '
           '[B1 重测](../2026-12-16_c0_mem_rerun/results.csv)。不读 attempt1。重算每个有效计时序列最后 20 个 CUDA event 的主路中位数、p10、p90，以及混跑两路独跑各 7 次中位数合成的重叠效率。与 CSV 一致。',
           '',f"35 行中 {statuses['ok']} 行 ok，{statuses['unsteady']} 行 unsteady，{statuses['unavailable']} 行 unavailable。"
           '审阅稿把常量 FP32 混跑也计为 unsteady，该行实际为 ok。所有混跑均不纳入单元上限。INT4 未通过原生指令检查。',
           '',f'FP64 FMA 为 {native:.4f} TFLOP/s。修正后读、写、复制为 {bw[0]:.1f}、{bw[1]:.1f}、{bw[2]:.1f} GB/s。'
           f'由读带宽估计的交点为 {native*1000/bw[0]:.3f} flop/byte。B2 热稳态未验证。以下只用于相对筛选。',
           '', '| 随机混跑 | 状态 | 重叠效率 | 主路下降 | INT8 保留 |','|---|---|---:|---:|---:|']
    for name in ('concurrency','fp64_plus_mma','fp64_plus_mma_streams'):
        row=data[name,'random']
        lines.append(f"| {name} | {row['status']} | {float(row['overlap']):.3f} | {float(row['primary_drop_pct']):.2f}% | {float(row['secondary_pct']):.2f}% |")
    lines+=['','FP64 两组有重叠迹象，仍损失约 7% 主路吞吐。不能从短时混跑推导实际应用的免费加速或功耗因果。',
            '', '## 2. 每侧 q=56、SIMT 合并成本 f=8 的模型',
            '', '以下为 effective FP64 TFLOP/s 条件上限。每列按 K 计算，行按 K=64 排序。完整逐 K 降序、参数、状态与相对原生倍数见 [ceilings.csv](ceilings.csv)。',
            '', '| 节点 | '+' | '.join(map(str,ks))+' |','|---|'+'---:|'*len(ks)]
    for row in groups[64]:
        name=row['node']
        lines.append('| '+name+' | '+' | '.join(f"{lookup[name,k]['ceiling']:.2f}" for k in ks)+' |')
    lines+=['','| K | RNS 模数 | 上限前四名 | M2 淘汰 |','|---:|---:|---|---|']
    for k,rows in groups.items():
        drop=', '.join(r['node'] for r in rows if r['decision']=='drop') or '无'
        lines.append(f"| {k} | {lookup['ModularInt8',k]['channels']} | "+' → '.join(r['node'] for r in rows[:4])+f' | {drop} |')
    lines+=['', '## 3. 计算口径与边界',
            '', '- q 为每侧定点位数预算。主表取审阅估算区间上端 56，另列 q=53、54 与 f=4、8、16 的交叉情形。q 相同不保证等误差。RNS 用生成器重建并核对 23 套表，以 P > 2K·2^(2q) 选最小 s。K=64 时 957.51/16=59.84，切片为 957.51/36=26.60，两者相差 2.25 倍，K≥4096 时为 36/17 倍。',
            '- 切片依 v0.2 §4.3 与 C 册 M1。d=ceil(q/β)，保留 d(d+1)/2 项，枚举满足 Kc·2^(2β)≤2^W 的片宽与对齐块长。**当 d·β>q 时必须左对齐切片**（高位满 β 位），否则右对齐尾项会恶化至 2^-49.7（SliceF16）乃至 2^-46.4（SliceF32Simt）。对 binary64 输入，仅 q≤52 可能在量化 RNE 时进位到 |X|=2^q；q≥53 时必有 |X|≤2^q−1，不会撑破 d 片。W=24 以 C1 已检验域为候选；FP32 累加平局向零，不保证通用 RNE。',
            '- TC 每块至少一条指令，未计块末归并。FP16 与 TF32 取 β=10、Kc=16、d=6（21 项）均为每 1–2 条 MMA 即归并的乐观值；固定 β=8、Kc=256（28 项）时，**SliceF16 回落至 8.88 TFLOP/s，SliceTf32 回落至 4.49 TFLOP/s**（低于 SliceE4 的 4.71）。BF16 受输入精度限制为 8 位；MXFP8 仅取尺度 1；E5M2 按 3 位。',
            '- SIMT 以各自实测速率计价，每项乘 1+f·ceil(K/Kc)/K。ModularImad 已按 2026-12-18 勘误 E-2 改为约 24 位两两互素奇模数（s=6、Kc≤131072）并计入同口径归约开销（原 31 位模数 Kc=8 若计入 f=8 归约开销将跌至约 2.5–3.1 TFLOP/s）；有符号 `mad.wide.s32` 吞吐仍待 ADR-0009 与实测确认。',
            '- **平衡有符号切片敏感性（`|X_p|≤2^(β−1)`，左对齐，q=56）**：SliceInt8 可取 β=8、d=7（28 项，上限 **34.20 TFLOP/s**，截断界 2^-55.41）；SliceF16 / SliceBf16 可取 β=9、d=7、Kc=256（28 项，上限 8.88 TFLOP/s，截断界由 2^-53.42 改善至 **2^-62.41**）；SliceMX8 可取 β=5、d=12（78 项，上限 **11.62 TFLOP/s**，截断界 2^-58.50）；SliceWide 可取 β=29、d=2（3 项，上限 7.41–7.85 TFLOP/s，截断界 2^-60.00）。供 ADR-0010 采纳。',
            '- M2 逐 K 对比原生 FMA。主表能估值的节点均高于原生，保留仅表示尚不能按此规则排除。未计编码、移位、CRT、访存及 TC 归并代价。没有计入多单元吞吐相加。',
            '', '## 4. 不能直接给数值排名的路线及契约',
            '', '| 路线 | 处理 |','|---|---|',
            '| ModularInt8 / ModularImad | 唯一重构且输入行列全 exact 时可达精确积一次 RNE，其他情形需量化界。Imad 待 ADR-0009。 |',
            '| ModularNarrow | 单一 E4M3 居中连续整数范围至 ±16，若沿用奇模数则 p≤33。这些奇数的最小公倍数仅 43 位，无法独立覆盖本表目标。INT4 无原生数据。混合模数另议，待 ADR-0008。 |',
            '| Slice 全族 | BOUNDED / FAST_FP64 要求截断与量化界同时成立。NATIVE_COMPAT 需另证。ADR-0010 尚未定稿。 |',
            f'| MultiwordF32 | 需 ADR-0011 的 CPU 序列。以全 FMA 乐观折算，成本达到 {float(data["fp32_fma","base"]["median"])/native:.2f} 条等价 FMA 即触及原生上限。×2 不直接认定 NATIVE_COMPAT。 |',
            '| GradedTail | FP16 累加、MXFP4 仅作消融，需 ADR-0013 的有向舍入误差界与尾项占比，限 FAST_FP64 / BOUNDED。 |',
            '| Hybrid / Scale2D / OutlierSplit | 依赖节点组合、真实离群分布与尺度合并开销。需 ADR-0007、0012 及组合实测。 |',
            '| Native | 供应商语义。严格预算仍需独立认证。 |',
            '', '复现命令为项目根目录下的 `python3 -B tools/report/ceilings.py`。脚本只读已有实验与基表，输出当前目录中的报告与 CSV。']
    return '\n'.join(lines)+'\n'
