# RESIDUUM STATUS · 2027-01-02

进度和实机证据。代码入口看 [CODEMAP](CODEMAP.md)，契约定义看 [contracts](contracts.md)。

## 当前性能

**新默认 `NativeLevel`（Top-32 CS + 单趟扫描 + `kStrassenMin=16384`，2027-01-02，[记录](../experiments/2027-01-01_dgemm_p2/summary.md)）**，RTX 5090，DGEMM，10 分钟三进程热稳态四分布正式协议（[出表](../experiments/2027-01-01_dgemm_p2/table.md)），格内是原生 FP64 的倍数，括号内是对 cuBLAS 13.8.0 模拟：

| 分布 | 2048³ | 4096³ | 8192³ |
|---|---|---|---|
| uniform | 16.4×（+158%） | 22.1×（+117%） | 24.4×（+68%） |
| normal | 16.3×（+97%） | 22.0×（+116%） | 24.4×（+68%） |
| phi=2 | 13.9×（+131%） | 18.4×（+93%） | 20.0×（+50%） |
| phi=4 | 11.7×（+110%） | 14.5×（+72%） | 16.2×（+43%） |

12 个点的 16,384 抽样误差（最大值和均方根）全部低于原生。`normal` 全尺寸降为 14 模，对 GEMMul8 INT8 fast 15 模：单分布三进程批次 2048 **+0.9%**（0.628 ms）、4096 **+20.2%**（3.594 ms）、8192 **+17.5%**（25.823 ms，区间全不重叠）；10 分钟连续热稳态四分布批次 4096 **+18.0%**（3.680 ms）、8192 **+16.7%**（26.787 ms），且相对 GEMMul8 14 模分别快 **+10.5%**、**+9.0%**。

**此前 2026-12-28 `NativeLevel` 基线（[记录](../experiments/2026-12-28_two_fights/summary.md)）**：

| 分布 | 2048³ | 4096³ | 8192³ |
|---|---|---|---|
| uniform | 17.9×（+142%） | 22.7×（+102%） | 24.8×（+53%） |
| normal | 16.6×（+129%） | 21.2×（+95%） | 22.5×（+43%） |
| phi=2 | 15.3×（+124%） | 19.1×（+92%） | 19.9×（+44%） |
| phi=4 | 12.8×（+107%） | 16.4×（+91%） | 16.0×（+39%） |

12 个点的抽样误差（最大值和均方根）都低于原生。同为 15 模对 GEMMul8：2048 快 0.5%–0.8%，4096 快 13.6%–15.0%，8192 未分出（中位数快约 6.5%）；`normal`、`phi=2`、`phi=4` 上我们的误差都更小。

**以下是旧默认 `NativeCompat` 的数据**（比原生准 28–102 倍）。RTX 5090，有效 FP64 TFLOP/s，括号内是对 cuBLAS 13.8.0 FP64 模拟，按[基准协议](bench_protocol.md)测（[记录](../experiments/2026-12-23_opt_protocol/summary.md)）。带 * 的 16384³ 来自[新旧对比](../experiments/2026-12-23_checklist/summary.md)，不按协议，没有同时测模拟：

| 分布 | 2048³ | 4096³ | 8192³ | 16384³ |
|---|---|---|---|---|
| uniform | 24.3（+121%） | 32.2（+73%） | 35.5（+30%） | 41.1* |
| normal | 20.6（+92%） | 27.4（+51%） | 31.2（+18%） | 未测 |
| phi=2 | 18.0（+78%） | 25.0（+51%） | 26.6（+14%） | 28.0* |
| phi=4 | 13.3（+45%） | 19.3（+35%） | 24.2（+25%） | 未测 |

抽样最大误差：`normal` 在 2048 上 137 ULP（少选 1 模的代价，契约比值仍是 0.089）、4096 和 8192 上 0.7–1.1 ULP（模拟 1.2–1.3），其余 0.5 ULP。cuBLAS 原生是 1.5–1.7 TFLOP/s。

对 GEMMul8 v3.5.8（满足同一误差界的最快设置）：`uniform` 4096 和 8192 基本打平，其余 10 个点它用时少 9%–36%。G4 未达到。

批量小矩阵、prepared 和 CPU 接入的变化见[优化清单](../experiments/2026-12-23_checklist/summary.md)。

真实能量景观（LJ38，kT 0.08，4096 个极小点，平方 58 次）：我们 2.57 秒，原生 4.87 秒，cuBLAS 模拟 3.07 秒，误差都小于 1e-12；GEMMul8 15 模 0.33 秒但概率少 80%（[记录](../experiments/2026-12-24_solver/network.md)）。

稀有事件概率（双势阱转移矩阵反复平方，4096 阶、30 kT）：我们 1.12 秒，原生 1.97 秒，cuBLAS 模拟 1.50 秒，三者误差都在 1e-10 以内。势垒 60 kT 时 GEMMul8 的 15、20 个模数都把概率算小几百倍以上（[记录](../experiments/2026-12-24_solver/summary.md)）。

真实负载 gpu4pyscf DF-MP2（16 H2O，def2-TZVPP）：原生 10.9 秒，拦截器 3.25 秒（只拦 cuBLAS 时 3.53 秒），cuBLAS 模拟 6.6–6.7 秒，GEMMul8 钩子 2.9–3.3 秒。同一体系 DF-HF 的 SCF：原生 6.53 秒，拦截器 3.88 秒（[cuTENSOR 拦截](../experiments/2026-12-24_track_n/summary.md)、[应用测试](../experiments/2026-12-24_apps/summary.md)）。

### df64 基础算术（2026-12-27）

[离线误差界](df64_bounds.md)覆盖输入转换、加减、乘、乘加和输出转换。CPU 测试通过 291 组输入 × 7 个表达式，另测预算和范围拒绝。尚未接入 GPU 调度。

### 积分内核（Track N，`df64` 的应用案例）

gpu4pyscf v1.8.1，B3LYP 直接积分，RTX 5090，不开拦截器。J、K、单分子梯度换成 `df64`（两个 float，约 47 位），再把任务切细让 SM 不空转。SCF + 梯度，秒：

| 体系 | 原生 FP64 | 只换 `df64` | 再切小任务 | **再切原函数循环** | 比原生 |
|---|---|---|---|---|---|
| 16 H2O，def2-TZVPP | 58.4 | 26.1 | 18.4 | **17.9** | 3.3× |
| 4 H2O，cc-pVQZ | 37.3 | 17.2 | 4.8 | **4.4** | 8.4× |
| H2S、HCl、HBr、H2O 各 2 个，def2-TZVPP | 155.0 | 56.7 | 50.2 | **11.5** | 13.5× |
| 二茂铁，def2-TZVPP | 416.8 | 171.2 | 115.4 | **56.3** | 7.4× |
| 8 H2O，aug-cc-pVTZ | 60.6 | 28.8 | 21.4 | **21.4** | 2.8× |

- 16 H2O 每版两遍，其余各一遍；SCF 轮数各版相同。
- **比原生的倍数是 `df64` 和任务切分合起来的，对外要分开讲**，见下表。
- 完整积分内核没有误差证明，正确性靠和上游双精度对比：K 55 类、梯度 55 类、J 28 类，没有一类超过 1e-9。各版之间能量差 ≤ 1.8e-11 Ha；梯度差除二茂铁外 ≤ 7.8e-12 Ha/Bohr。
- 二茂铁梯度差 1.6e-9 到 7.8e-9，来自两次 SCF 的收敛点不同：同一密度下每一步只差 ≤ 5.2e-12。

原生内核也加同样的切分，把两部分分开（[对照](../experiments/2026-12-25_balance/summary.md)）：

| 体系 | 原生 s | 原生 + 切分 s | `df64` + 切分 s | 切分的倍数 | **`df64` 的倍数** | 合计 |
|---|---|---|---|---|---|---|
| 16 H2O，def2-TZVPP | 58.4 | 37.7 | 18.0 | 1.55× | **2.10×** | 3.3× |
| 4 H2O，cc-pVQZ | 37.3 | 8.1 | 4.4 | 4.6× | **1.82×** | 8.4× |
| H2S、HCl、HBr、H2O 各 2 个，def2-TZVPP | 155.0 | 25.2 | 11.5 | 6.2× | **2.20×** | 13.5× |
| 二茂铁，def2-TZVPP | 416.8 | 126.6 | 56.3 | 3.3× | **2.25×** | 7.4× |
| 8 H2O，aug-cc-pVTZ | 60.6 | 41.6 | 21.5 | 1.46× | **1.94×** | 2.8× |

16 H2O 逐步的变化，都是 12 轮：

| 版本 | SCF s | 梯度 s | 合计 s | 记录 |
|---|---|---|---|---|
| 原生 FP64 | 47.9 | 10.5 | 58.4 | |
| 只有求根和梯度收缩 | 44.6 | 7.4 | 52.1 | [track_n](../experiments/2026-12-24_track_n/summary.md) |
| K 展开内核 | 34.9 | 7.4 | 42.3 | [K](../experiments/2026-12-25_df64_k/summary.md) |
| K 全部 | 31.0 | 7.4 | 38.4 | 同上 |
| 加 J | 21.4 | 7.4 | 28.8 | [J](../experiments/2026-12-25_df64_j/summary.md) |
| 加梯度 | 21.4 | 4.7 | 26.1 | [梯度](../experiments/2026-12-25_df64_grad/summary.md) |
| 切小任务 | 14.5 | 3.9 | 18.4 | [任务切分](../experiments/2026-12-25_balance/summary.md) |
| **切原函数循环** | **14.2** | **3.7** | **17.9** | 同上 |

其他体系：[只换 `df64`](../experiments/2026-12-25_df64_systems/summary.md)、[切分之后](../experiments/2026-12-25_balance/summary.md)。

### 密度拟合 DFT（拦截器）

16 H2O，def2-TZVPP，B3LYP：白做的证明从 4444 次降到 204 次，SCF 10.54 → 8.65 s，梯度 5.25 → 4.83 s，能量不变（[track_n 第 5 节](../experiments/2026-12-24_track_n/summary.md)）。原生测过两次，SCF 11.46 和 12.73 s，所以比原生快 25%–32%。

### FP32 扩展（D 册，2026-12-28）

按[D 册施工计划](plans/2026-12-27-residuum-construction-plan-D-fp32.md)推进，逻辑由消费级 FP64 顺延到 FP32：

- **D0a 满载增量**（[记录](../experiments/2026-12-28_fp32_d0a/summary.md)）：RTX 5090 三批实测。FP32 与 INT8 MMA 分给不同 warp 不重叠；穿插在同一 warp 内有稳定重叠。3 源 FFMA 每 SM 4 block 稳态墙钟下，插 20% INT8 MMA 时 FP32 保留 95.4%（79.0 → 75.3 TFLOP/s），INT8 出 120.5 TOPS，按 6 次乘法折算理想净收益 +20.8%，盈亏线 $r^* \in [25, 40]$（未计打包、合并与取数）。原生 SGEMM 大方阵 2048/4096/8192 为 57.2 / 57.6 / 60.9 TFLOP/s，单跑 INT8 为 944 TOPS。
- **D1 切片误差扫描**（[记录](../experiments/2026-12-28_fp32_slices/summary.md)）：CPU 精确有理数核对。**6 次乘法（$b=8$）可用**，正常分布 $K=96\text{–}192$ 时 RMS 误差为原生 FP32 的 1.0–2.7×（Hartley $K=192$ 为 2.6e-7 对 2.4e-7）；**5 次乘法出局**（误差 8–22×）；`phi1` 起宽动态范围须走原生。
- **D2 成本预算（合成形状集）**（[记录](../experiments/2026-12-28_fp32_d2/summary.md)）：RTX 5090 实测 22 组形状（`2048/4096/8192` 方阵与 `M∈{4096,32768}, N/K∈{128,256}` 矩形，各分 `NT`/`NN`）。
  - **大方阵全线大胜（未融合即达标）**：不复用权重（`L=1`）已比原生 FP32 快 **1.34×–1.56×**，固定权重稳态 **1.39×–1.63×**（如 `4096³ NT` 2.589 → 1.589 ms），融合上限 **1.49×–1.86×**；4 组 `--check` 相对 FP64 RMS 误差 2.2e-7–3.7e-7。
  - **窄矩形（`N, K ≤ 256`）全军覆没**：单次 INT8 仅 40–243 TOPS，6 次乘法无净收益（未融合 0.19×–0.69×，混跑上限 0.99×–1.10×），直接走原生 FP32。
- **D3 融合内核和接口**（[记录](../experiments/2026-12-29_fp32_d3/summary.md)）：经接口、权重固定，2048³–8192³ 是原生 FP32 的 1.71–2.12 倍，误差是原生的 1.0–2.6 倍；不合适的形状和数据自动走原生。内部原型，不在 `libresiduum.so`。
- **STRATA 尾项专用内核**（[记录](../experiments/2026-12-28_hartley_fold/summary.md)）：折叠版 `hartley.cuh` 与两级裁剪变换版 `lines.cuh`。RTX 5090 实测：

| 网格 | 选用版本 | 耗时 µs | 比 cuBLAS | 比 cuFFT | 相对 RMS 误差 |
|---:|---|---:|---:|---:|---:|
| 96³ | 折叠版 | **14.3** | 2.46× | 1.65× | 1.5e-7 |
| 128³ | 两级版（折叠版 27.5） | **26.7** | 2.74× | 1.35× | 1.8e-7 |
| 192³ | 两级版 | **70.6** | 4.21× | 1.47× | 2.3e-7 |

两版误差均不劣于 cuBLAS / cuFFT，CuPy 包装 `tail.py` 已在 STRATA 真实 Green 表上验证（84³–256³，力差约 1e-7）。接入文档与图已交付 STRATA，本项目侧收口。STRATA 已接入（2026-12-29），26 万粒子整步省 13%–30%，200 万粒子省 2%–4%。

## 进度

| 任务 | 状态 | 证据 |
|---|---|---|
| M0 Task 0–6 | 完成 | [验收](acceptance/2026-12-16_task0-6.md) |
| C0 / C1 / C2 | 完成 | [勘误](acceptance/2026-12-18_audit_errata.md)、[C2 报告](../experiments/2026-12-16_ceilings/report.md) |
| M1 Task 9–12 | 完成 | [Task 9](../experiments/2026-12-18_task9_fulda/summary.md)、[10–11](../experiments/2026-12-18_task10_11_fulda/summary.md)、[12](../experiments/2026-12-18_task12_fulda/summary.md) |
| M2 Task 16–17 通用形状、α/β | 完成 | [记录](../experiments/2026-12-21_m2_task16_17/summary.md) |
| M2 Task 18 契约、planner | 完成 | [记录](../experiments/2026-12-22_m2_task18/summary.md)、[U1 放宽](../experiments/2026-12-22_m2_relaxed_u1/summary.md)、[离群分离](../experiments/2026-12-22_m2_outlier_split/summary.md) |
| M2 Task 19 runtime | 完成 | [同步路径](../experiments/2026-12-22_m2_task19_sync/summary.md)、[运行时](../experiments/2026-12-22_m2_task19_runtime/summary.md) |
| M2 Task 21 C 接口、动态库 | 完成 | [记录](../experiments/2026-12-22_m2_task21_abi/summary.md) |
| M2 Task 22 批量 DGEMM | 完成 | [记录](../experiments/2026-12-22_m2_task22_batched/summary.md) |
| M2 Task 23 验收包 | 完成。G3 通过，**G4 未达到** | [记录](../experiments/2026-12-22_m2_gates/summary.md)、[测试矩阵](../tests/contract_suite/MATRIX.md) |
| M3 Task 24 LD_PRELOAD 拦截器 | 完成，B 册必测项在 5090 上通过 | [说明](interpose.md)、[记录](../experiments/2026-12-22_m3_interpose/summary.md) |
| 下界起点、CRT 一次估商、分段扫描 | 完成 | [记录](../experiments/2026-12-22_phi2_bound/summary.md) |
| 1 层 Strassen-Winograd（≥ 8192） | 完成 | [记录](../experiments/2026-12-22_strassen_probe/summary.md) |
| 沿 K 切段、每段单独缩放 | 完成 | [ADR-0017](adr/0017-scaled-panels.md)、[记录](../experiments/2026-12-24_solver/summary.md) |
| modgemm 升级（TMA） | 完成 | [记录](../experiments/2026-12-22_modgemm_tma_fulda/summary.md) |
| Task 8 基准协议 | 完成，合成矩阵、DF-MP2 真实矩阵和应用都测过 | [协议](bench_protocol.md)、[记录](../experiments/2026-12-23_protocol/summary.md)、[应用](../experiments/2026-12-24_apps/summary.md) |
| 拦截器：分阶段时间、抓取真实矩阵（2026-12-23） | 完成，5090 上测试通过 | [说明](interpose.md)、[真实矩阵误差](../experiments/2026-12-23_protocol/summary.md) |
| M3 Task 25 CPU 端 CBLAS / Fortran 接入 | 完成，5090 上测试通过。三档 budget 输出逐位相同（8192³：工作区 5376 / 3072 / 1280 MiB，最长内核 23 / 25 / 6 ms，总时间 29.9 / 29.6 / 30.6 ms） | [说明](host_blas.md)、[盈亏数据](../experiments/2026-12-23_protocol/summary.md)、[budget](../experiments/2026-12-24_solver/raw/budget.csv) |
| M4 Task 27 ZGEMM | 4M、2M、拦截 `cublasZgemm` 完成，5090 回归通过；正式测速完成：12 个点里 11 个快于 cuBLAS 模拟，8192 `phi=4` 慢 6%（[记录](../experiments/2026-12-23_opt_protocol/summary.md)） | [ADR-0014](adr/0014-zgemm-one-real-product.md)、[ADR-0015](adr/0015-zgemm-2m.md)、[记录](../experiments/2026-12-23_zgemm/summary.md) |
| 拦截 cuTENSOR 收缩、熔断器（2026-12-24） | 完成 | [说明](interpose.md)、[记录](../experiments/2026-12-24_track_n/summary.md) |
| Track N 积分内核：J、K、单分子梯度 | 完成；只在直接积分、单个密度矩阵上做 | [K](../experiments/2026-12-25_df64_k/summary.md)、[J](../experiments/2026-12-25_df64_j/summary.md)、[梯度](../experiments/2026-12-25_df64_grad/summary.md)、[换体系](../experiments/2026-12-25_df64_systems/summary.md)、[任务切分](../experiments/2026-12-25_balance/summary.md) |
| D 册 D0a FP32 满载增量（2026-12-28） | 完成；5090 三批实测，同 warp 穿插有正净收益 | [记录](../experiments/2026-12-28_fp32_d0a/summary.md) |
| D 册 D1 切片误差扫描（2026-12-28） | 核心结论完成（6 次 b=8 可用，5 次出局）；在线证书待补 | [记录](../experiments/2026-12-28_fp32_slices/summary.md) |
| STRATA 尾项专用 FP32 内核（2026-12-28） | 完成并在 STRATA 验证，本项目侧收口 | [记录](../experiments/2026-12-28_hartley_fold/summary.md) |
| D 册 D2 成本预算（2026-12-28） | 合成集完成；大方阵未融合已 1.34×–1.63×，窄矩形（N,K≤256）淘汰 | [记录](../experiments/2026-12-28_fp32_d2/summary.md) |
| D 册 D3 FP32 融合内核和接口（2026-12-29） | 完成，5090 上测试通过，memcheck 0 错误 | [记录](../experiments/2026-12-29_fp32_d3/summary.md) |
| 默认精度改为 `NativeLevel`（2026-12-28） | 完成；复数、批量、预编码仍走 `NativeCompat` | [记录](../experiments/2026-12-28_two_fights/summary.md) |
| 源码审查整改 12 条（2026-12-29） | 完成，5090 回归通过，没有重新测速 | [记录](../experiments/2026-12-29_review_fixes/summary.md) |
| DGEMM P0–P4（2027-01-02） | 完成：契约审计 7/7 收口、8192 关闭 Strassen、Top-32 CS `NativeLevel` 与单趟 CS 扫描落地；5090 全回归通过 | [P1](../experiments/2027-01-01_dgemm_p1/summary.md)、[P2/P4](../experiments/2027-01-01_dgemm_p2/summary.md) |
| Task 7–8 roofline 与对抗基线、Task 13–15 | 未按原计划单独交付 | |

## 已定的事

- **定位（2026-12-27）**：项目讲的是方法，即用余数表示（INT8）和两个 float（`df64`）算 FP64；gpu4pyscf 是应用案例。不以追别人的版本和速度为目标。写法见[项目总览](OVERVIEW.md)。
- **主打消费级（2026-12-27）**：主要对照是 5090 上测过的 cuBLAS 模拟和 GEMMul8；B200 和苹果硬件上的工作只引用，不比速度。写法见[定位](POSITIONING.md)。
- **方向（2026-12-24）**：INT8 后端进入维护阶段，启动原设计中的 Track N。
- **另外三件事**：
  - 接受 2048 `normal` 的 137 ULP，不留余量。
  - CPU 流水线停在现状：代码保留、默认关、不再投入。原定默认开，2026-12-24 改为关，因为项目主线是 GPU。
  - 先用小实验验证「求解器会因 GEMM 误差失败」，成立再做 BLAS-3 / LAPACK。结果不成立，所以不做；会失败的是转移矩阵反复平方（[记录](../experiments/2026-12-24_solver/summary.md)）。
- **沿 K 切段写进库**（2026-12-24），[ADR-0017](adr/0017-scaled-panels.md)。低温 LJ38 上它没有用（[记录](../experiments/2026-12-24_solver/network.md)）。
- 不追 GEMMul8 的速度（D-M2）。D-N 选 gpu4pyscf 的密度拟合 MP2 / HF。U4 暂缓。许可证 MIT。

## 没做的

- [contract_audit](acceptance/2026-12-29_contract_audit.md) 全部 7 条已修复并通过 5090 回归。

方法：
- `df64` 的可靠性边界：已知的三处变差和缺的规则见[项目总览](OVERVIEW.md)第 2、5 节。
- 两条路线同时开启没测过；估算上限约 1.16 倍，依据见同处。

FP32 扩展（D 册，范围冻结见 [ADR-0018](adr/0018-fp32-scope.md)，D3 方案见 [D3 设计稿](plans/2026-12-28-fp32-d3-design.md)）：
- D2 补充：接入真实 MLIP 形状。`N, K ∈ {512, 1024}` 已扫（[记录](../experiments/2026-12-28_fp32_d2/summary.md)）。
- D3 融合内核和带原生回退的接口已完成，MPFR 参考、TF32 对比、长 K 和显存占满也都测过（[记录](../experiments/2026-12-29_fp32_d3/summary.md)）。
- D4 应用验证先放下。

积分内核：
- 启动内核的固定开销：混合团簇有 4365 个类，K 里不到 0.3 ms 的类占一半时间。
- 密度拟合梯度 `sum_ejk_int3c2e_ip1`（换之前 SM 活动 8%）；多密度矩阵的 `md_j_4dm_*`、`*_multidm`、`*_sum`。

矩阵乘库：
- ZGEMM、批量、预编码接入 `NativeLevel`；Cauchy-Schwarz 逐向量定标目前只在 `FixedModuli` 里，还没推广到 `NativeLevel`。
- CPU 流水线要默认开的话，先按 `8:2048` 重测盈亏数据并改时间模型。
- ZGEMM 8192 `phi=4` 是唯一慢于 cuBLAS 模拟的点（−5.8%），走 4M、21 模。
- Strassen 没和离群分离、分块组合；8192 与 16384 之间没测。
- V1（`fused_v1.cu`）的 SMEM swizzle 有 bank 冲突，没修；V1 不是默认路径。
- Strassen 和批量的 CRT 内核有几十字节栈，没查出原因。
- DF-MP2 里 256×944×(431–943) 仍有 72 次证明不了，每次很小。
- ADR-0009（`ModularImad`）、ADR-0010（切片族）未起草。
- DSYRK / ZHERK（Task 28）、DTRSM / ZTRSM（Task 29）、POTRF：按上面的决定不做，规格在 B 册。

论文：对外说 novelty 之前要做 prior-art 调研（设计稿 v0.2 §14）。第一轮网上检索做完（2026-12-27）：
- **两个 float 算积分不是首创**：[cuEST](https://docs.nvidia.com/cuda/cuest/release-notes.html) v0.2.0 起用在密度拟合 Coulomb、势能积分、PCM、VV10，密度拟合 J/K 梯度也有开关。它的四中心直接 J/K（v0.3.0）[文档](https://docs.nvidia.com/cuda/cuest/direct_jk.html)没有这个选项，并写明面向 FP64 全速的数据中心卡。四中心 J、K、梯度用两个 float，没检索到先例。
- **消费卡直接 J/K 的主要对手是 GBra**（[2612.36883](https://arxiv.org/abs/2612.36883)，2026-12-22）：小积分 FP32、大积分 FP64，RTX 3090 上比 gpu4pyscf 1.9.2 快 4.1–4.5 倍。和我们没有同条件对比。
- **自动选位数、误差有证明不是独有**：NVIDIA [2611.19008](https://arxiv.org/abs/2611.19008)（cuBLAS 开发版，带原生回退）、Carson 和 Ma [2612.11504](https://arxiv.org/abs/2612.11504)（MATLAB 模拟）。前者保证经典界 k·2⁻⁵³·|A||B|，我们的量化误差界不带 k。
- 基线 gpu4pyscf v1.8.1 已旧，检索到的最新版是 v1.9.4；1.9.0 更新过四中心内核（#936），没测。

## 文档

- [基础库分层、依赖、检查点与提交协议](FOUNDATION.md)
- [G0 逐条证据](../experiments/2026-12-16_g0/summary.md) · [完整日志](../experiments/2026-12-16_g0/run.log)
- [A 册 Task 0–15](plans/2026-12-16-residuum-construction-plan-A-m0-m1.md) · [B 册 Task 16–33](plans/2026-12-16-residuum-construction-plan-B-m2-m6.md) · [C 册 多后端 C0–C7](plans/2026-12-16-residuum-construction-plan-C-fp64-backends.md)
- [设计稿 v0.2](../RESIDUUM_design_v0.2.md)（v0.1 原文 [保留](../RESIDUUM_design.md)） · [来源登记](PROVENANCE.md)

---

# 历史记录（按时间，保留当时的说法）

## 长期维护增量

[ADR-0005](adr/0005-long-term-infrastructure.md) 明确公开接口、数值语义、计划失效、后端准入和变更验证。公开头目标只传递 include 目录。C11/C++20 版本检查对照 CMake 版本。新增 [reference_contract](../tests/common/reference_contract.cpp)，对全部 23 套基表核对精确小矩阵、padding 与拒绝后输出不变。

本次重跑最小 CPU 构建 2/2、含 GMP/MPFR 的 CPU 构建 6/6，SM86/89/120 设备检查重新编译通过。最小构建的两项已包含在六项内。复现命令见 [README](../README.md)。以下保留原 G0 自验时的测试数量。

## 初始 G0 交付

| 任务 | 结果 |
|---|---|
| 0 | CMake 预设、C11/C++20 版本头、缺 GMP 负向测试、ADR。181 当前无 Ninja，改用 Unix Makefiles，gpu-host 预设保留 Ninja |
| 1–2 | 整数 binary64 解码、RNE、行列统计归约和量化 |
| 3 | 基表视图、余数、宽整数、CRT-E 与独立 Garner |
| 4 | 位数预算、唯一性和分块检查、CPU 参考 GEMM、RefDebug、GMP/MPFR 对照、生成器 |
| 5 | CTest 5/5、Python 25/25、golden 重放一致，SM86/89/120 算术头仅编译通过 |

验收方原有 Python 参考、测试、生成器与生成表均保持原样。未安装软件，未修改远端环境。D6 许可当时未定（2026-12-22 定为 MIT），D7 未做版本库操作。

## Task 6 · gpu-host 实机自验

D3 使用项目私有的便携 CMake 3.31.8 和 Ninja 1.13.1。仅子进程修改 PATH，在 gpu-host 临时目录编译，退出自动清理。复现时在项目根目录运行 `bash tools/fingerprint/fetch.sh`，再在 gpu-host 执行 `python3 -B tools/fingerprint/run_fulda.py`。仅用于已核对的 Linux x86_64 与 CUDA 13.4 环境。

RTX 5090，SM120，驱动 615.71.09，170 SM。INT8 16×8×32 探针的两组常量输出分别为 516128 和 524288，固定 seed 181 的随机组也全部正确。共 384/384，memcheck 0 errors。未运行大矩阵、端到端 GPU 算术链或性能测试。首轮数值正确但未捕获 sanitizer 摘要，修正日志通道后重新验证。

[完整设备与逐项输出](../experiments/2026-12-16_fingerprint_fulda_165341/fingerprint.json) · [构建与 nvidia-smi 原始记录](../experiments/2026-12-16_fingerprint_fulda_165341/run.log) · [memcheck](../experiments/2026-12-16_fingerprint_fulda_165341/memcheck.log) · [首轮记录](../experiments/2026-12-16_fingerprint_fulda_165313/run.log)

## C0 / C1 · 2026-12-16

- [C1 实机报告](../experiments/2026-12-16_tc_numerics_fulda_185533/summary.md) 覆盖 10 个配置、16,100 个用例。memcheck 与二进制重放通过，CPU 离线核对通过。观察到 FP32 平局与块缩放误差差异，已作为观察报告接受。
- [C0 自检和测量准备](../benchmarks/micro/README.md) 首版 17 项已知答案与 memcheck 通过。反汇编暴露 uniform 指令和宽乘外提，已修正，181 编译验证 16 项目标指令，INT4 原生吞吐不可用。该版本的后续复跑结果见下节。用户要求本轮只做正确性和测量准备，无正式测速或 C2 排序。

## C0 / C1 审阅整改 · 2026-12-16

- [C1 多项补测](../experiments/2026-12-16_tc_dense_fulda_192501/summary.md) 六种 FP32 累加输入格式，域内 98,496 例逐位一致，另有 48 例越界观察。memcheck 0 errors，181 独立反解及逐字节重放通过。ADR-0010 的 W=24 仍是候选，MXFP4 排除出精确域。
- [C0 修订版](../benchmarks/micro/README.md) 覆盖 C0-1 至 C0-5。[gpu-host 正确性](../experiments/2026-12-16_c0_check_fulda_193016/run.log) 35/35，memcheck 0 errors，21/22 模式通过指令准入，INT4 只记录数值。离线合成测试 7/7。本次只获准运行 --check，未跑 --measure。新协议的稳态和并发效率仍待实际验证。

## 后续交接

**C0 正式测速 2026-12-16 19:45–19:55 已完成**（`experiments/2026-12-16_c0_fulda/`，[结果审阅](acceptance/2026-12-16_c0_results_review.md)）：MMA/SIMT 全部有效，FP64+MMA 重叠效率 0.92–0.99、FP32+MMA 不重叠；显存带宽 B1 已查明（网格大于驻留容量，每批 block 的数据片落在 L2）并修复重测：读 1700、写 1502、复制 1277 GB/s，FP64 屋脊点约 1.16 flop/byte。上机前验收方做了 R1/R2 最小修改。

验收方 2026-12-16 审阅 C0/C1（[记录](acceptance/2026-12-16_c0-c1_review.md)）：C1 作为观察报告接受，当时要求补多项满幅探针；复审（同一记录 §3）：C1 满幅补测通过，W=24 可写入 ADR-0010；C0 修订版需再改 R1（门禁不得中止整次运行）、R2（浮点随机幅度 ±255）后报 E3。

2026-12-16 范围扩展为全部计算单元的 FP64 加速（[ADR-0006](adr/0006-scope-fp64-acceleration-all-units.md)），各单元按「有啥用啥」分工，统一由算术计划 IR 组合和认证（[ADR-0007](adr/0007-arithmetic-plan-ir.md)）。C0/C1 不依赖 D4。修订版正确性检查、复审和首次 C0 实测已完成。

Task 7 需要 D4 确定 CUTLASS 版本与来源。正式 roofline 需要独占 GPU 和 E3 机时计划。Task 8 前再落实 GEMMul8 和 cuBLAS 基线版本。SM86/89 仍限算术头编译。

B 册 U1–U3 当时未定（2026-12-22 已定，见 [contracts](contracts.md)）。FixedPlan 无条件执行原生分支的成本与严格契约失败处理见 FOUNDATION §4。未改写原始施工稿。

## C2 离线上限初稿 · 2026-12-16

[报告](../experiments/2026-12-16_ceilings/report.md) · [逐 K 计算表](../experiments/2026-12-16_ceilings/ceilings.csv) · [生成器](../tools/report/ceilings.py)。以 C0 原始计时与 B1 修复后的重测为准。35 行合并结果中 28 ok、5 unsteady、2 unavailable。三个随机混跑均为 unsteady，重叠效率只作观察。B2 尚未做。未新增 GPU 作业。

q=56、f=8 为临时比较假设，另列敏感性分析。待复核 ADR-0009/0010 的参数及切片截断成本。按 C 册，C2 排序待验收与用户确认，尚无 DGEMM 加速结论。离线回归 `python3 -B tools/report/test_ceilings.py` 3/3 通过。

## 2026-12-18 独立核查与勘误

详见 [核查与勘误记录](acceptance/2026-12-18_audit_errata.md)。核心实测数据与 G0/C1/C0 结论成立；已登记 6 项勘误（E-1 至 E-6），包括 `c0_results_review.md` 漏算 `imad_wide`（`SliceWide` 上限接近 `SliceF32Simt` 2×）、C2 对 `ModularImad`（`kc=8` 零约减成本）和 `SliceTf32`（`kc=16` 零归并成本）的高估、切片左对齐与 `(d-1)` 截断因子约束，以及 `FP32 + INT8 MMA` 不重叠的执行管线互斥机理（已同步修正 ADR-0007 与设计稿 v0.2）。随后已完成 `ulp_distance` 无溢出修复、C2 上限模型修订与本机 `build/core`（2/2）/`build/cpu-181`（6/6）重配。

## M1 Task 9 · SM120 GPU `scan_matrix` + `encode_matrix`（2026-12-18）

已在 `gpu-host` RTX 5090 实机完成并通过全部必测项（[实机记录](../experiments/2026-12-18_task9_fulda/summary.md)）：`scan.cu` / `encode.cu` 零 spill、32–38 registers、SASS 确认 **0 条 FP64 算术指令**；16 组 golden、64 组形状、`ld` padding NaN、`1024×1024` 非有限、RF1/5/6/8、`q=80` 128-bit `umax`、`2048×2048 phi=4`（2.38 s）全部与 CPU 逐字节一致，`compute-sanitizer memcheck` 0 errors。

## M1 Task 10 & 11 · CUTLASS v4.9.0、SM120 `modgemm` 与 V0 端到端 GPU DGEMM（2026-12-18）

已浅克隆 CUTLASS v4.9.0（`0383f97e16189dd5872503395e2f9be7dcf26c3f`，登记于 [PROVENANCE](PROVENANCE.md)），并完成 Task 10（`modgemm` / `modgemm_tn` / `modgemm_tn_batched`）与 Task 11（V0 端到端 GPU DGEMM），详见 [实机记录](../experiments/2026-12-18_task10_11_fulda/summary.md)（原始日志在 `raw/`）：
- **Task 10 正确性与 SASS**：16 组 golden × 16 模、512 组尾部形状、跨 chunk（`K` 至 266,240）、负向溢出陷阱、canary/padding、`512³` 全量精确校验、`2048³ / 4096³ / 8192³` `fast_path` 抽检与单模/批处理全矩阵 `memcmp` 全部 PASS；`memcheck` 0 errors、0 spill、0 `.satfinite`。
- **Task 10 G1 同形公平对照（带 `output_verify=PASS`）**：
  - `1:1` 单模 vs CUTLASS `Gemm`：`2048³` `74.4%`（422.1 / 566.9）、`4096³` **83.6%**（574.1 / 687.1）、`8192³` **80.2%**（598.9 / 747.2）。
  - `16:16` 批处理 vs CUTLASS `GemmBatched`：`2048³` **84.4%**（555.2 / 658.0）、`4096³` `75.9%`（526.3 / 693.6）、`8192³` **84.3%**（538.8 / 639.4）。

## M1 Task 12 · V0-TN 提速、V1 融合 CRT、A 册补测与精确核对（2026-12-18）

详见 [实机记录](../experiments/2026-12-18_task12_fulda/summary.md)（原始日志在 `raw/`）：
- **A 册大尺寸与多分布验证**：`512³` 6 分布与 `2048³`（`uniform`/`phi=4`）V0 vs V1 全矩阵 `memcmp` 逐位一致；`512³ / 2048³ / 4096³ / 8192³` 经 4096 点 `exact_gemm_bits` 精确核对：`uniform` 全部 **4096/4096 为 `0 ULP`**，`normal` `max_e_norm`（`9.02e-18`）优于 cuBLAS-Emu（`1.79e-17`）。
- **RTX 5090 端到端 DGEMM（持久化 Workspace，有效 FP64 TFLOP/s）**：
  - `uniform`（**同精度成立**）：`2048³` Native `1.66` / Emu `10.59` / **V0 `17.82`（+68.3%）** / V1 `8.81`；`4096³` `1.70` / `17.46` / **V0 `25.69`（+47.1%）** / V1 `11.40`；`8192³` `1.70` / `25.12` / **V0 `27.75`（+10.5%）** / V1 `12.53`。
  - `phi=4`（**非同精度，不计为领先**）：Emu 自适应增模保 `2 ULP` 降速至 `9.27 / 14.48 / 19.66`；固定 `s=16` V0 保持 `17.51 / 25.44 / 27.60` 但精度退化至 `2.2e-11..6.7e-11`（`certify` 仅保 CRT 重构、不保 FP64 精度）。后续由 M2 自适应 `s` + `Scale2D`/`OutlierSplit` 补齐。

## M1 小结（2026-12-18 的原文）

对照的 cuBLAS 实际是 13.11.0，不是文中写的 13.8.0，见 [更正](../experiments/2026-12-22_contract_bench_fulda/summary.md)。

**当前进度：M0 Task 0–6 与 C0/C1/B1/C2 已完成（含 [2026-12-18 核查勘误](acceptance/2026-12-18_audit_errata.md)）；D4 CUTLASS v4.9.0 已克隆；M1 Task 9–12（`scan`/`encode`/`modgemm`/`V0`/`V1`）已在 `gpu-host` RTX 5090 实机完成验证（含 `512³–8192³` `fast_path` 核对、A 册 `512³` 多分布与 `2048³` V0/V1 全矩阵 `memcmp`、4096 点精确 `exact_gemm_bits` 校验、`memcheck` 0 errors 及完整原始日志归档）。** 在 M1 支持域（`α=1, β=0, NN, 列主序, s=16`）下，仅在 **`uniform [-1,1)`** 上同精度口径成立（V0 全部 4096/4096 为 `0 ULP` vs cuBLAS-Emu `1 ULP`），端到端有效 FP64 吞吐为 **17.82 / 25.69 / 27.75 TFLOP/s**（`2048³ / 4096³ / 8192³`，10.7×–16.3× 原生，+10.5% 至 +68.3% 领先 cuBLAS 13.8.0 Ozaki 模拟）。G1 同形公平对照：`1:1` 单模为 `74.4% / 83.6% / 80.2%`，`16:16` 批处理为 `84.4% / 75.9% / 84.3%`（尚未在全部尺寸统一达标）。`certify` 只保证 CRT 无溢出重构、不保证 FP64 精度；`phi=2/4` 宽动态范围自适应调度待 M2 补齐。尚未发布稳定 ABI。

## 批处理 modgemm 诊断（2026-12-18）

[实机记录](../experiments/2026-12-18_batched_diag_fulda/summary.md)：
- 逐模启动在三个尺寸上都慢于 3D 批处理，V0 默认不变。
- `bench_modgemm` 测到 526 TOPS 而 V0 内是 611 TOPS（4096），差异来自输入数据（随机 int8 慢 11%）和运行之间是否空闲。
- 8192 上空闲 20 ms 与连续运行相差 18%，性能表的计时口径待统一。

## M2 Task 16 & 17 · 通用形状与 α/β epilogue（2026-12-21）

[实机记录](../experiments/2026-12-21_m2_task16_17/summary.md)（原始日志在 `raw/`）。新驱动 `src/blas/gemm/dgemm.{h,cu}`：支持 `NN/NT/TN/TT`（转置在 scan/encode 阶段吸收，modgemm/CRT 内核不变）、任意 ld、64 位形状、退化形状、参考 BLAS 的参数序号；α/β epilogue 按 B 册 Task 17 锁定表（U4 默认），V0 与 V1 都支持。只做了正确性，没有测速：
- gpu-host：Task 16 全部必测（4 ops × {1,33,64,129}³ × uniform/phi=4，V0/V1 各 512 例；ld/padding/8 字节偏移各 336 例；退化；非法参数）与 Task 17 全部 GPU 必测逐位一致；`test_v0` 回归通过；两个测试的 memcheck 子集 0 errors。
- 181：GMP 逐元素核对扩展认证界，949,399 个元素 0 反例；`layout_offsets` 与 `__int128` 一致；`build/m2-cpu` ctest 8/8。
- SASS：mode 0（α=1, β=0）0 条 FP64 指令；寄存器和 spill 与 12-18 相同。另外核实到，多 chunk 路径的 `modgemm_tn_128x128_kernel<false>`（344 B）与 N≥4 的 `fused_v1` 在 12-18 的构建里就有 spill，「0 spill」只对单 chunk 的 V0 成立。

## M2 Task 18 · 精度契约、认证、planner（2026-12-22）

[实机记录](../experiments/2026-12-22_m2_task18/summary.md)。U1–U3 按 B 册默认，用户 2026-12-22 确认。扫一遍数据得到与 `q` 无关的统计量，选最小可证的 `s`。697 个认证计划、802,652 个元素用 GMP 核对 0 反例；契约模式与 CPU 参考逐位一致，V0、V1 各 167 例；memcheck 0 errors。

## M2 Task 19（SyncPlan 部分）· 原生回退与分块（2026-12-22）

[实机记录](../experiments/2026-12-22_m2_task19_sync/summary.md)。不可证、非有限输入走专用原生 handle，与直接调用逐位相同；workspace 或显存不足时按 M/N 分块，结果逐位不变。未做：`FixedPlan`、workspace pool、`PreparedMatrix`、diagnostics 接口、K 方向 streaming。

## 契约模式基准与 12-18 对照更正（2026-12-22）

[基准](../experiments/2026-12-22_contract_bench_fulda/summary.md)：
- 对 cuBLAS 13.8.0 模拟，`uniform` 默认模式 2048 +66%、4096 +29%、8192 −2%；`normal` 为 +16% / −16% / −34%；`phi=2/4` 退回原生。
- 12-18 的基准实际加载了 cuBLAS 13.11.0（当天升级装的 CUDA 13.5），用原程序重跑已证实；数字可复现，只是版本标错。

## modgemm 升级：TMA + 256×128×128（2026-12-22）

[实机记录](../experiments/2026-12-22_modgemm_tma_fulda/summary.md)。modgemm 连续运行 539 → 674 TOPS（8192）。默认模式 `uniform` 对 cuBLAS 13.8.0 模拟：2048 +79%、4096 +53%、8192 +21%（33.63 TFLOP/s）。全部 GPU 回归通过，memcheck 0 errors。`normal` 8192 仍慢 20%，`phi=2/4` 仍退回原生。

## U1 放宽为 bound ≤ u·|A||B|（2026-12-22）

[实机记录](../experiments/2026-12-22_m2_relaxed_u1/summary.md)。S 的严格下界由 1–3 个额外 INT8 平面给出。默认模式对 cuBLAS 13.8.0 模拟：`uniform` +79% / +52% / +21%，`normal` +60% / +36% / +10%，`phi=2` +24% / +12% / −5%（2048 / 4096 / 8192）。`phi=4` 仍退回原生，需要 `OutlierSplit`。

## 离群分离，ADR-0012（2026-12-22）

[实机记录](../experiments/2026-12-22_m2_outlier_split/summary.md)。默认契约下 `phi=4` 不再退回原生：9.96 / 15.08 / 20.55 TFLOP/s（2048 / 4096 / 8192），对 cuBLAS 13.8.0 模拟 +8% / +4% / +5%，最大误差 0.5 ULP。四种分布 × 三个尺寸里 11 个领先，只剩 `phi=2` 8192 慢 5%。

## 下界起点、CRT、扫描（2026-12-22）

[实机记录](../experiments/2026-12-22_phi2_bound/summary.md)。宽动态范围少做一趟下界 GEMM；CRT 求商从 13 轮比较加减改成一次整数估商；op(A) 的扫描只读一次显存。`phi=2` 8192 对模拟从 −5% 到 +3.4%，12 项全部领先。

## 1 层 Strassen-Winograd（2026-12-22）

[实机记录](../experiments/2026-12-22_strassen_probe/summary.md)。在模环上做，结果逐位不变。编码 + 乘 + CRT 在 16384 净赚 13.0%，8192 净赚 1.6%，4096 净亏。M、N、K 都 ≥ 8192、不用离群分离、显存放得下时自动启用。`uniform` 16384 为 41.18 TFLOP/s，对模拟 +32%。

## M2 Task 19 完成：运行时（2026-12-22）

[实机记录](../experiments/2026-12-22_m2_task19_runtime/summary.md)。句柄、workspace 池、`FixedPlan`、`PreparedMatrix`、诊断、K 分段、graph 捕获。复用编码后的 A 省 6–17% 的时间，A 和 B 都复用省 11–32%。`FixedPlan` 不带原生分支时慢 0–3%，带上则慢约 20 倍。同样显存下 M/N 分块快于 K 分段，保持默认。

## M2 Task 21 · C 接口与动态库（2026-12-22）

[记录](../experiments/2026-12-22_m2_task21_abi/summary.md)。`include/residuum/*.h` 是纯 C11，`libresiduum.so` 只导出 24 个 `residuum_*` 函数。设备端标量、固定计划、预编码、graph 捕获、诊断都可从 C 调用。ABI 尚未宣布稳定。

## M2 Task 22 · 批量 DGEMM（2026-12-22）

[记录](../experiments/2026-12-22_m2_task22_batched/summary.md)。478 批逐成员逐位一致。N ≥ 256 快于原生和 cuBLAS 模拟（2048×4：18.06 对 1.67 / 11.34 TFLOP/s），N ≤ 128 慢于原生，还没有自动切换。
