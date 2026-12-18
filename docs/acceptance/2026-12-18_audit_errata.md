# 独立核查与勘误记录 · 2026-12-18

**范围：** 对 M0 Task 0–6（G0）、C0 正式测速与 B1 带宽重测、C1 数值探针与满幅补测、C2 离线上限初稿，以及 `RESIDUUM_design_v0.2.md`、`ADR-0007` 进行代码、原始日志、SASS 反汇编、warp 时间戳（`*.warps.bin`）与数学公式的独立复核。

**总评：** 底层实测数据、CPU 算术实现与核心战略判断均成立；但文档与 C2 建模中存在以下 6 项需要更正或标注的偏差与前后矛盾。历史验收稿与原始实验产物保持原样，本勘误作为后续 C2 修订与 ADR-0008–0013 定稿的依据。

---

## 1. 复核通过的基准事实（无须返工）

- **G0 / CPU 算术**：Python oracle 25/25、`test_ceilings.py` 3/3、`test_measure.py` 7/7、C++ 6 个测试二进制（在 `tests/integer_oracle/golden` 目录下运行）全部通过；核心算术头（`binary64.h`、`quantize.h`、`wide_uint.h`、`crt_e.h`、`crt_g.h`、`certify.h`、`plan_bits.h`）边界条件核对无误。
- **Task 6 / C1**：`verify_tc.py`（16,100 例）与 `tc_dense.py --replay`（98,496 域内零反例 + 48 越界）离线逐字节复核通过；在 `|init| + Σ|a_k b_k| ≤ 2²⁴` 且乘积为整数的限定域下，`W = 24` 成立。
- **C0 / B1 原始数据**：`roofline.cu` 与 `measure.py` 的 op 计数公式、SASS 指令流、遥测时钟换算全部吻合硬件理论倍比（FP16→FP32 512、FP16→FP16 1024、普通 FP8 1024、INT8/MXFP8 2048、MXFP4 4096 ops/SM/clk；FP64 2.00、IMAD.LO 64.1、IMAD.HI 31.4 inst/SM/clk；INT4 走 236 条 `CALL.REL.NOINC`）；B1 显存读 1700.1 GB/s 与屋脊点 ≈ 1.16 flop/byte 准确。
- **并发实测**：解析 `*.warps.bin` 的 SM0 时间线确认，`fp64_plus_mma` 的 `ones` 与 `random` 每轮 FP64 周期数完全一致（均为 `2004.8 cycles/loop`），证明 `random` 组 7.2% 下降几乎纯属 575W 功耗墙降频（2895 → 2685 MHz，比值 92.75% vs 实测 92.82%），几乎无执行管线争用；`concurrency`（FP32 + INT8 MMA）总周期 `365.2M ≈ 183.5M + 183.5M`，确实无有效重叠。

---

## 2. 勘误清单

| 编号 | 位置 | 原说法 / 原建模 | 核查结论与更正 |
|---|---|---|---|
| **E-1** | `docs/acceptance/2026-12-16_c0_results_review.md` §4 | 「IMAD 在 SM120 上是半速，整数 SIMT 切片相对 FP32 SIMT 没有优势」 | **前后矛盾，不成立。** 审阅稿 §4 只估算了 32 位 `imad_lo`，漏算了 64 位宽乘 `imad_wide`。在 C2（`ceilings.py`）中，`SliceWide`（`β=28, d=2`）上限达 **7.41–7.85 TFLOP/s**，接近 `SliceF32Simt`（3.84–4.18 TFLOP/s）的 2 倍；即便不做三角截断、算满全部 4 项精确乘积也有约 5.9 TFLOP/s。待补测有符号 `mad.wide.s32` 吞吐（C0 当前仅测了 `mad.wide.u32`）。 |
| **E-2** | `tools/report/ceilings.py` L118–125、`experiments/2026-12-16_ceilings/report.md` §2 | `ModularImad` 取 31 位模数、`kc = 8`，但按 `cost = s` 计算上限（6.25 / 5.00 TFLOP/s），约减成本记为 0 | **明显高估。** 同表中的 `SliceWide` 在 `kc = 128` 时都计入了 `f = 8` 归并成本，而 `ModularImad` 每 8 条 `IMAD.WIDE` 就要对 64 位累加器做一次 31 位模约减，实际开销可能折损 40%–50% 上限。若改用设计稿 §4.2 建议的约 24 位模数（`s = 6`、`kc ≈ 131072`），约减成本可忽略，上限约 **4.17 TFLOP/s**，需在 ADR-0009 定稿时修正 C2 口径。 |
| **E-3** | `tools/report/ceilings.py` L132、`experiments/2026-12-16_ceilings/report.md` §3 | 所有 TC 切片节点均令 `merge = 0`，选出 `SliceF16` 与 `SliceTf32` 均为 `β=10, kc=16`（21 项），报告仅提醒 `SliceF16` 偏乐观 | **漏标 `SliceTf32` 同源高估。** `kc = 16` 意味着每 1 条 FP16 MMA 或每 2 条 TF32 MMA 就必须把 FP32 累加器刷入宽整数并清零。固定 `β = 8, kc = 256`（28 项）时，`SliceF16` 从 11.83 降至 8.88 TFLOP/s，**`SliceTf32` 同步从 5.99 降至 4.49 TFLOP/s**（低于 `SliceE4` 的 4.71）。 |
| **E-4** | `RESIDUUM_design_v0.2.md` §4.3、`tools/report/ceilings.py` L88–99 | 切片展开写成 $X=\sum_{p=1}^d X_p 2^{\beta(d-p)}$ 且仅按 `q = 56`、`d = ⌈q/β⌉` 比较，未注明对齐方式与 `(d-1)` 放大因子 | **缺少左对齐约束。** 当 `d·β > q`（如 `SliceF16` `6×10=60`、`SliceF32Simt` `7×9=63`）时，若按右对齐切片，丢弃 `p+q ≥ d+2` 的尾项相对 `2^112` 会恶化到 `2^-49.7` 乃至 `2^-46.4`（远大于 `2^-53`）。ADR-0010 必须明确**左对齐**（高位满 `β` 位），并计入 `(d-1)` 项叠加因子（如 `SliceInt8` `7·2^-56 ≈ 2^-53.2`、`SliceMX8` `13·2^-56 ≈ 2^-52.4`）。同时，若改用平衡有符号数字（`|X_p| ≤ 2^(β-1)`），INT8 可取 `β=8`（`d=7`, 28 项）、E4M3 可取 `β=5`（`d=12`, 78 项），C2 当前对切片位宽实则偏保守。 |
| **E-5** | `docs/adr/0007-arithmetic-plan-ir.md` §6、`RESIDUUM_design_v0.2.md` §2.3、`docs/acceptance/2026-12-16_c0_results_review.md` §2 | 将 `FP32 + INT8 MMA` 不重叠归因为「每个 scheduler 每拍只发射一条指令，FP32 满速占满发射槽」 | **实测结论正确，机理归因不完整。** C0 反算显示 `IMMA.16832` 每 sub-partition 每 **16 拍才发射 1 条**（仅占 6.25% 发射槽）；若仅为发射槽竞争，重叠效率应约 93%，而非实测的 `-5%`。真正原因是 SM120 上 **Tensor Core 与 FP32 FMA 共享执行数据通路/管线**，在执行期互斥；而 FP64 走独立执行管线，故能与 MMA 达到 99% 重叠。 |
| **E-6** | 多处细节与构建缓存 | (a) `c0_results_review.md` 写 6 项 `unsteady`；(b) `imad_wide` 测得 25.6 inst/SM/clk；(c) `MXFP8` 相对普通 FP8 为 1.8×；(d) `design_v0.2` 写 `32607 MiB` / `cuBLAS 13.8.0.4`；(e) `build/` CMake 缓存路径 | (a) 实际 `results.csv` 为 **5 项** `unsteady`（`concurrency,ones` 为 `ok`，C2 报告已纠正）；(b) `roofline.cu` 中 `IMAD.WIDE.U32 R8, R4, R8, R8` 存在累加器低半作自乘数，是否受端口/依赖拖累低于 `imad_hi`（31.4/SM/clk）待复测；(c) `MXFP8` 同频（`ones`）下是精确 **2.0×**，`random` 降至 1.83× 因 575W 功耗墙降频至 2640 MHz（普通 FP8 为 2842 MHz）；(d) `32607 MiB` 为 `nvidia-smi` 物理总显存，`cudaGetDeviceProperties` 返回 `32202.3 MiB`，`fingerprint.json` 记录 `cublas` 为 `13.8.0`；(e) `build/` 缓存残留迁移前路径 `/home/ruigengji/RESIDUUM`，重跑 `ctest` 前须重新 configure。 |

---

## 3. 已同步更新的现行文档

- `docs/adr/0007-arithmetic-plan-ir.md`：修正 §6 第 4 行与 §1 的并发机理说明（E-5）。
- `RESIDUUM_design_v0.2.md`：同步 §2.1 显存口径备注（E-6）、§2.3 并发机理说明（E-5）、§4.3 切片左对齐与 `(d-1)` 截断因子备注（E-4）。
- `docs/STATUS.md` 与 `docs/HANDOFF.md`：登记本勘误记录指针，提醒后续 C2 修订与 ADR-0009/0010 采纳 E-1 至 E-6。
