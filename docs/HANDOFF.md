# RESIDUUM 交接 · 2026-12-18

只记当前在哪、下一步、指针。推导和结果见正式文档。

## 1. 必读（按顺序）

1. [RESIDUUM_design_v0.2.md](../RESIDUUM_design_v0.2.md)：设计稿。v0.1 原文保留给 A/B 册的 `§` 引用。
2. [ADR-0006](adr/0006-scope-fp64-acceleration-all-units.md)（范围）、[ADR-0007](adr/0007-arithmetic-plan-ir.md)（算术计划 IR、各单元岗位、已纠正的说法）。
3. [STATUS.md](STATUS.md)：施工进度与全部实机证据链接。
4. `docs/plans/` 的 A / B / C 三册施工计划。
5. `docs/acceptance/`：Task 0–6 验收记录、C0/C1 审阅与复审记录、[2026-12-18 独立核查与勘误](acceptance/2026-12-18_audit_errata.md)。

**ncu：** `fulda` 上 `cyanus` 账号没有 GPU 性能计数器权限（`ERR_NVGPUCTRPERM`），不改系统权限。需要 `ncu` 时把完整命令交给用户跑。

**机器与同步：** 本机代码在 `/home/kasuga/RESIDUUM`；`fulda`（RTX 5090，`ssh cyanus@192.168.4.199`）的临时同步目录在 `/home/cyanus/scratch/residuum`，CUDA 13.4.2 在 `/usr/local/cuda-13.4`。

**fulda 2026-12-18 13:19–13:24 升级：** 驱动 615.71.09 → 620.70.10，并新装 CUDA 13.5。`/usr/local/cuda` 现在指向 13.5（nvcc 13.5.79，cuBLAS 13.11.0.59），`cuda-13.4`（nvcc 13.4.92，cuBLAS 13.8.0.4）仍保留。12-16 的 C0/C1/B1/C2/指纹数据是在驱动 615 下测的，12-18 的 Task 9–12 是在驱动 620 下测的，两批之间对照属于跨驱动比较。复现 12-18 的数字要显式使用 `cuda-13.4`。

---

## 2. 当前进度总览（2026-12-18）

| 项 | 状态 | 关键结果与证据 |
|---|---|---|
| A 册 Task 0–6（G0 + 指纹） | 已验收通过 | CPU `build/core` 2/2、`build/cpu-181` 6/6、Python oracle 28/28；5090 INT8 探针 384/384 |
| C0 / C1 / B1 / C2 | 已完成并完成 2026-12-18 勘误修订 | `W=24` 成立；屋脊点 ≈ 1.16 flop/byte；已修 `ulp_distance` 溢出、`ModularImad` 24-bit 口径、`SliceTf32` 与平衡切片敏感性（[勘误](acceptance/2026-12-18_audit_errata.md)、[C2 报告](../experiments/2026-12-16_ceilings/report.md)） |
| D4 CUTLASS | 已克隆登记 | `third_party/cutlass/` 浅克隆 NVIDIA CUTLASS `v4.9.0`（`0383f97e16189dd5872503395e2f9be7dcf26c3f`，[PROVENANCE](PROVENANCE.md)） |
| M1 Task 9 (`scan` + `encode`) | 已在 5090 实机通过 | 零 spill、0 条 FP64 指令、Barrett 零除法编码 + K-major A 合并转置（`4096³` 编码 0.62 ms），`memcheck` 0 errors（[summary](../experiments/2026-12-18_task9_fulda/summary.md)） |
| M1 Task 10 (`modgemm` / `modgemm_tn_batched`) | 已在 5090 实机通过（含 `512³–8192³` `fast_path` 核对） | 尾部/跨 chunk/canary/负向陷阱/`512³` 全量/`2048³–8192³` `fast_path` 抽检与单模-批处理 `memcmp` 全部 PASS，`memcheck` 0 errors，0 `.satfinite`，0 spill。同形公平 G1：`1:1` 单模 `74.4% / 83.6% / 80.2%`，`16:16` 批处理 `84.4% / 75.9% / 84.3%`（[summary](../experiments/2026-12-18_task10_11_fulda/summary.md) + `raw/`） |
| M1 Task 11 & 12（V0-TN-Batched & V1-Fused） | 已在 5090 实机通过并补齐 A 册必测 | V0/V1 小形状逐位一致，`512³` 6 分布与 `2048³` V0==V1 全矩阵 `memcmp` 一致，`memcheck` 0 errors；`512³–8192³` 4096 点精确 `exact_gemm_bits` 校验 `uniform` 全部 **0 ULP**。`uniform` 同精度端到端有效 FP64 TFLOP/s：`2048³` **17.82**（+68.3% vs Emu）、`4096³` **25.69**（+47.1%）、`8192³` **27.75**（+10.5%）；`phi=4` 已实测但非同精度（[summary](../experiments/2026-12-18_task12_fulda/summary.md) + `raw/`） |

---

## 3. 已知局限与关键实测发现

1. **宽动态范围精度（`phi=2/4`）与 `certify` 边界**：4096 点精确 `exact_gemm_bits` 核对显示，`uniform` 上 V0 (`s=16`) 在 `512³–8192³` 全部 **4096/4096 为 `0 ULP`**（cuBLAS-Emu `1 ULP`），`normal` 上 `max_e_norm`（`9.02e-18`）优于 cuBLAS-Emu（`1.79e-17`）；但在 `phi=2/4` 上 `cuBLAS-Emu` 靠自适应增模保 `2 ULP`（吞吐降至 `19.66 TFLOP/s`），而当前 `certify` 仅保证 CRT 重构无溢出、不保证 FP64 精度，固定 `s=16` 会返回 `Ok` 且误差达 `~1e-11`。M2 自适应 `s ∈ [12..24]` + `Scale2D` / `OutlierSplit` 是宽动态范围的必要能力。
2. **V1-Fused 初版（`64×32`）**：功能逐位正确、`0` 字节 `d_R`（`512³` 6 分布与 `2048³` 与 V0 全矩阵 `memcmp` 一致），但受限于 `64×32` 仅 1/3 算术强度（`8192³` 12.53 TFLOP/s），低于 V0-TN-Batched（27.75 TFLOP/s）。按 GC22，当前默认路径锁定 V0-TN-Batched。

---

## 4. 下一步

1. **M2 生产化路线**：自适应 `s` 调度器 + `Scale2D` / `OutlierSplit`（在 `phi=2/4` 上追平 `cuBLAS-Emu` 的 `2 ULP`），补齐 `NN/NT/TN/TT` 转置与 `alpha/beta` epilogue（Task 16–19，建议在 `pack_rne` 中吸收 `alpha` 指数以防过早上下溢）。
2. **大矩阵极限冲刺**：在精确模环上验证 1 层 Strassen-Winograd（`8192³ / 16384³`，零精度损失再提速 ~12%–14%），以及大 tile V1 融合（`128×64` + SMEM 暂存 CRT）。
3. **C3 数学 ADR**：起草 ADR-0009（`ModularImad` 24-bit）与 ADR-0010（切片族：`W=24`、左对齐、平衡有符号数字、`q≥53` 无进位定理）。
4. **待用户拍板**：D5（GEMMul8 基线）、D6（许可证）、U1–U3 契约口径（Task 18 前）、U4（`alpha` 指数吸收）、D-N（Track N/D 真实负载）。
