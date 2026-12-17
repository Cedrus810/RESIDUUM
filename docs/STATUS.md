# RESIDUUM STATUS · 2026-12-16

**当前进度：M0 的 Task 0–6 已于 2026-12-16 通过独立验收（[验收记录](acceptance/2026-12-16_task0-6.md)）。** 暂无生产 DGEMM、稳定 ABI 或性能结论。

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
