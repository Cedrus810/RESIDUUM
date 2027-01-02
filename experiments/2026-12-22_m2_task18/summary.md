# M2 Task 18 · 精度契约、认证、planner · 2026-12-22

2026-12-22。U1–U3 取 B 册默认。只做正确性，**没有测速**。

**平台：** `gpu-host` RTX 5090，驱动 620.70.10，nvcc 13.4.92；CPU 侧在本机 `build/m2-cpu`。构建命令见 [build.sh](build.sh)，`src/kernels/sm120` 没有改动，复用 12-21 的目标文件。

## 1. 交付

| 文件 | 内容 |
|---|---|
| `include/residuum/contract.h` | `Accuracy {NativeCompat, Bounded, FastFp64}`、`Contract`（内部使用，Task 21 定稿） |
| `src/arithmetic/bounds/directed.h` | 64 位有效位、向上舍入的非负数运算；契约不等式左端全部用它，只会把可证判成不可证 |
| `src/dispatcher/features/stats.h`、`scan_stats.{h,cu}` | 与 `q` 无关的 `ProblemStats`，host 规格与 GPU 实现。扫一遍操作数即可试所有 `s`，指数由统计量直接算出，不再读数据 |
| `src/dispatcher/planner/{planner.h, planner.cpp, certify.cpp}` | `plan_select`（最小可证 `s`，V0 超出 `workspace_limit` 时改 V1）、`plan_certify`、序列化、`PlanCache` |
| `src/blas/gemm/dgemm.{h,cu}` | `DgemmPlan::contract` 非空时走 scan → plan → certify → 执行；固定 `s` 的原路径行为不变 |
| `src/blas/gemm/layout.h` | `gemm_layout`：驱动与 planner 共用同一份 workspace 布局 |

**缓存语义：** 命中只提供 `s` 的候选值，仍要在本次统计量上证明「`s` 可证且 `s−1` 不可证」，所以结果与调用历史无关。

## 2. 验证

| 项 | 结果 | 日志 |
|---|---|---|
| 认证保守性：15 组生成器配置 × 4 形状（≤64³）× 12 种契约，GMP 有理数核对 | 697 个认证计划、802,652 个元素，0 反例；23 个判为 Native | [planner_cpu.log](raw/planner_cpu.log) |
| 向上舍入运算对 GMP | 200,000 组通过 | 同上 |
| `s` 对 K 与容差的单调性 | 8,280 次选择通过 | 同上 |
| 定向用例（整数小矩阵、phi=4 大 K、NaN、架构、workspace、篡改计划）、序列化 1,000 次往返与截断/版本、缓存 | 通过 | 同上 |
| planner 测试在 ASan + UBSan 下 | 通过，无报告 | [planner_asan.log](raw/planner_asan.log) |
| CPU 回归 | 9/9 | [ctest_cpu.log](raw/ctest_cpu.log) |
| GPU 统计量 == host 规格 | 222 个矩阵逐字段一致 | [test_contract.log](raw/test_contract.log) |
| `s=2..24` × V0/V1 与 CPU 参考逐位一致 | 92 例 | 同上 |
| 契约模式与 CPU 参考逐位一致（4 ops、α/β、ld、偏移） | V0、V1 各 167 例；9 例拒绝且 C 不变 | 同上 |
| 回归 `test_dgemm_shapes`、`test_epilogue`、`test_v0` | 全部通过 | `raw/` 同名日志 |
| memcheck（`test_contract`、`test_epilogue` 子集） | 0 errors | `raw/memcheck_*.log` |
| `scan_stats` 的 SASS | 0 条 FP64 指令，0 spill（14 条 I2F/F2I 是整数除法用的 32 位浮点倒数） | [sass_scan_stats.log](raw/sass_scan_stats.log) |

## 3. 真实尺寸上选到的 `s`

[choose_basis.cu](choose_basis.cu)，方阵，各分布一组随机数据（[choose_basis.log](raw/choose_basis.log)）：

| 分布 | NativeCompat 2048 | NativeCompat 8192 | FastFp64 2048 | FastFp64 8192 |
|---|---|---|---|---|
| uniform | 16 | 16 | 16 | 16 |
| normal | 23 | 原生 | 17 | 17 |
| phi=2 | 原生 | 原生 | 16 | 16 |
| phi=4 | 原生 | 原生 | 15 | 16 |

- `NativeCompat`（默认）只要有一行不 exact 就退回原生。8192 上 `normal` 需要 q=(81,91)，超过 24 个模数的预算。
- `FastFp64` 按行列最大值归一，动态范围越宽反而越容易通过。它在 `phi=4` 上选 15–16 个模数，和 12-18 固定 `s=16` 时误差 `~1e-11`（以 |A||B| 归一）的设置基本相同。**通过 `FastFp64` 不等于追平 cuBLAS 模拟的 2 ULP。**
- 因此宽动态范围要靠 `Scale2D` / `OutlierSplit`（C 册 ADR-0012），自适应 `s` 解决不了。

## 4. 限制

- 契约不等式只约束量化界 `bound_ij`；最终舍入的 ½ ulp 与 α/β epilogue 是另外的项。`NativeCompat` 下若乘积 T 落入次正规或上溢，再乘很大或很小的 α，结果可以与原生不同。
- `Bounded` 用的充分条件是「相对项或绝对项单独成立」，不合并两者，可能比必要的保守。
- 契约模式要求 M、N、K < 2³¹。`workspace_limit` 不含统计量缓冲区（每行/列 24 字节）。
- 小问题阈值不启用（等 Task 23 数据），`ContractNotProvable` 目前只作内部兜底。
