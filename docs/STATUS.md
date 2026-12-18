# RESIDUUM STATUS · 2026-12-18

**当前进度：M0 Task 0–6 与 C0/C1/B1/C2 已完成（含 [2026-12-18 核查勘误](acceptance/2026-12-18_audit_errata.md)）；D4 CUTLASS v4.9.0 已克隆；M1 Task 9–12（`scan`/`encode`/`modgemm`/`V0`/`V1`）已在 `fulda` RTX 5090 实机完成验证（含 `512³–8192³` `fast_path` 核对、A 册 `512³` 多分布与 `2048³` V0/V1 全矩阵 `memcmp`、4096 点精确 `exact_gemm_bits` 校验、`memcheck` 0 errors 及完整原始日志归档）。** 在 M1 支持域（`α=1, β=0, NN, 列主序, s=16`）下，仅在 **`uniform [-1,1)`** 上同精度口径成立（V0 全部 4096/4096 为 `0 ULP` vs cuBLAS-Emu `1 ULP`），端到端有效 FP64 吞吐为 **17.82 / 25.69 / 27.75 TFLOP/s**（`2048³ / 4096³ / 8192³`，10.7×–16.3× 原生，+10.5% 至 +68.3% 领先 cuBLAS 13.8.0 Ozaki 模拟）。G1 同形公平对照：`1:1` 单模为 `74.4% / 83.6% / 80.2%`，`16:16` 批处理为 `84.4% / 75.9% / 84.3%`（尚未在全部尺寸统一达标）。`certify` 只保证 CRT 无溢出重构、不保证 FP64 精度；`phi=2/4` 宽动态范围自适应调度待 M2 补齐。尚未发布稳定 ABI。

- [基础库分层、依赖、检查点与提交协议](FOUNDATION.md)
- [G0 逐条证据](../experiments/2026-12-16_g0/summary.md) · [完整日志](../experiments/2026-12-16_g0/run.log)
- [A 册 Task 0–15](plans/2026-12-16-residuum-construction-plan-A-m0-m1.md) · [B 册 Task 16–33](plans/2026-12-16-residuum-construction-plan-B-m2-m6.md) · [C 册 多后端 C0–C7](plans/2026-12-16-residuum-construction-plan-C-fp64-backends.md)
- [设计稿 v0.2](../RESIDUUM_design_v0.2.md)（v0.1 原文 [保留](../RESIDUUM_design.md)） · [来源登记](PROVENANCE.md)

## 长期维护增量

[ADR-0005](adr/0005-long-term-infrastructure.md) 明确公开接口、数值语义、计划失效、后端准入和变更验证。公开头目标只传递 include 目录。C11/C++20 版本检查对照 CMake 版本。新增 [reference_contract](../tests/common/reference_contract.cpp)，对全部 23 套基表核对精确小矩阵、padding 与拒绝后输出不变。

本次重跑最小 CPU 构建 2/2、含 GMP/MPFR 的 CPU 构建 6/6，SM86/89/120 设备检查重新编译通过。最小构建的两项已包含在六项内。复现命令见 [README](../README.md)。以下保留原 G0 自验时的测试数量。

## 初始 G0 交付

| 任务 | 结果 |
|---|---|
| 0 | CMake 预设、C11/C++20 版本头、缺 GMP 负向测试、ADR。181 当前无 Ninja，改用 Unix Makefiles，fulda 预设保留 Ninja |
| 1–2 | 整数 binary64 解码、RNE、行列统计归约和量化 |
| 3 | 基表视图、余数、宽整数、CRT-E 与独立 Garner |
| 4 | 位数预算、唯一性和分块检查、CPU 参考 GEMM、RefDebug、GMP/MPFR 对照、生成器 |
| 5 | CTest 5/5、Python 25/25、golden 重放一致，SM86/89/120 算术头仅编译通过 |

验收方原有 Python 参考、测试、生成器与生成表均保持原样。未安装软件，未修改远端环境。D6 许可未定，D7 未做版本库操作。

## Task 6 · fulda 实机自验

D3 使用项目私有的便携 CMake 3.31.8 和 Ninja 1.13.1。仅子进程修改 PATH，在 fulda 临时目录编译，退出自动清理。复现时在项目根目录运行 `bash tools/fingerprint/fetch.sh`，再在 fulda 执行 `python3 -B tools/fingerprint/run_fulda.py`。仅用于已核对的 Linux x86_64 与 CUDA 13.4 环境。

RTX 5090，SM120，驱动 615.71.09，170 SM。INT8 16×8×32 探针的两组常量输出分别为 516128 和 524288，固定 seed 181 的随机组也全部正确。共 384/384，memcheck 0 errors。未运行大矩阵、端到端 GPU 算术链或性能测试。首轮数值正确但未捕获 sanitizer 摘要，修正日志通道后重新验证。

[完整设备与逐项输出](../experiments/2026-12-16_fingerprint_fulda_165341/fingerprint.json) · [构建与 nvidia-smi 原始记录](../experiments/2026-12-16_fingerprint_fulda_165341/run.log) · [memcheck](../experiments/2026-12-16_fingerprint_fulda_165341/memcheck.log) · [首轮记录](../experiments/2026-12-16_fingerprint_fulda_165313/run.log)

## C0 / C1 · 2026-12-16

- [C1 实机报告](../experiments/2026-12-16_tc_numerics_fulda_185533/summary.md) 覆盖 10 个配置、16,100 个用例。memcheck 与二进制重放通过，CPU 离线核对通过。观察到 FP32 平局与块缩放误差差异，已作为观察报告接受。
- [C0 自检和测量准备](../benchmarks/micro/README.md) 首版 17 项已知答案与 memcheck 通过。反汇编暴露 uniform 指令和宽乘外提，已修正，181 编译验证 16 项目标指令，INT4 原生吞吐不可用。该版本的后续复跑结果见下节。用户要求本轮只做正确性和测量准备，无正式测速或 C2 排序。

## C0 / C1 审阅整改 · 2026-12-16

- [C1 多项补测](../experiments/2026-12-16_tc_dense_fulda_192501/summary.md) 六种 FP32 累加输入格式，域内 98,496 例逐位一致，另有 48 例越界观察。memcheck 0 errors，181 独立反解及逐字节重放通过。ADR-0010 的 W=24 仍是候选，MXFP4 排除出精确域。
- [C0 修订版](../benchmarks/micro/README.md) 覆盖 C0-1 至 C0-5。[fulda 正确性](../experiments/2026-12-16_c0_check_fulda_193016/run.log) 35/35，memcheck 0 errors，21/22 模式通过指令准入，INT4 只记录数值。离线合成测试 7/7。本次只获准运行 --check，未跑 --measure。新协议的稳态和并发效率仍待实际验证。

## 后续交接

**C0 正式测速 2026-12-16 19:45–19:55 已完成**（`experiments/2026-12-16_c0_fulda/`，[结果审阅](acceptance/2026-12-16_c0_results_review.md)）：MMA/SIMT 全部有效，FP64+MMA 重叠效率 0.92–0.99、FP32+MMA 不重叠；显存带宽 B1 已查明（网格大于驻留容量，每批 block 的数据片落在 L2）并修复重测：读 1700、写 1502、复制 1277 GB/s，FP64 屋脊点约 1.16 flop/byte。上机前验收方按用户「那么你 handoff 然后跑起来」做了 R1/R2 最小修改，见 [HANDOFF](HANDOFF.md) §2。

验收方 2026-12-16 审阅 C0/C1（[记录](acceptance/2026-12-16_c0-c1_review.md)）：C1 作为观察报告接受，当时要求补多项满幅探针；复审（同一记录 §3）：C1 满幅补测通过，W=24 可写入 ADR-0010；C0 修订版需再改 R1（门禁不得中止整次运行）、R2（浮点随机幅度 ±255）后报 E3。

2026-12-16 范围扩展为全部计算单元的 FP64 加速（[ADR-0006](adr/0006-scope-fp64-acceleration-all-units.md)），各单元按「有啥用啥」分工，统一由算术计划 IR 组合和认证（[ADR-0007](adr/0007-arithmetic-plan-ir.md)）。C0/C1 不依赖 D4。修订版正确性检查、复审和首次 C0 实测已完成。

Task 7 需要 D4 确定 CUTLASS 版本与来源。正式 roofline 需要独占 GPU 和 E3 机时计划。Task 8 前再落实 GEMMul8 和 cuBLAS 基线版本。SM86/89 仍限算术头编译。

B 册 U1–U3 未定。FixedPlan 无条件执行原生分支的成本与严格契约失败处理见 FOUNDATION §4。未改写原始施工稿。

## 最新进度 · C2 离线上限初稿

[报告](../experiments/2026-12-16_ceilings/report.md) · [逐 K 计算表](../experiments/2026-12-16_ceilings/ceilings.csv) · [生成器](../tools/report/ceilings.py)。以 C0 原始计时与 B1 修复后的重测为准。35 行合并结果中 28 ok、5 unsteady、2 unavailable。三个随机混跑均为 unsteady，重叠效率只作观察。B2 尚未做。未新增 GPU 作业。

q=56、f=8 为临时比较假设，另列敏感性分析。待复核 ADR-0009/0010 的参数及切片截断成本。按 C 册，C2 排序待验收与用户确认，尚无 DGEMM 加速结论。离线回归 `python3 -B tools/report/test_ceilings.py` 3/3 通过。

## 2026-12-18 独立核查与勘误

详见 [核查与勘误记录](acceptance/2026-12-18_audit_errata.md)。核心实测数据与 G0/C1/C0 结论成立；已登记 6 项勘误（E-1 至 E-6），包括 `c0_results_review.md` 漏算 `imad_wide`（`SliceWide` 上限接近 `SliceF32Simt` 2×）、C2 对 `ModularImad`（`kc=8` 零约减成本）和 `SliceTf32`（`kc=16` 零归并成本）的高估、切片左对齐与 `(d-1)` 截断因子约束，以及 `FP32 + INT8 MMA` 不重叠的执行管线互斥机理（已同步修正 ADR-0007 与设计稿 v0.2）。随后已完成 `ulp_distance` 无溢出修复、C2 上限模型修订与本机 `build/core`（2/2）/`build/cpu-181`（6/6）重配。

## M1 Task 9 · SM120 GPU `scan_matrix` + `encode_matrix`（2026-12-18）

已在 `fulda` RTX 5090 实机完成并通过全部必测项（[实机记录](../experiments/2026-12-18_task9_fulda/summary.md)）：`scan.cu` / `encode.cu` 零 spill、32–38 registers、SASS 确认 **0 条 FP64 算术指令**；16 组 golden、64 组形状、`ld` padding NaN、`1024×1024` 非有限、RF1/5/6/8、`q=80` 128-bit `umax`、`2048×2048 phi=4`（2.38 s）全部与 CPU 逐字节一致，`compute-sanitizer memcheck` 0 errors。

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
