# 精度契约抽象与实现审计清单

日期：2026-12-29

## 总览

可证明契约（`NativeCompat`、`Bounded`、`FastFp64`）的数学推导、向上舍入方向、离群分离、逐元素修补、沿 K 切段、复数 2M 路径以及 `df64` 离线绝对误差界均自洽且无原则性错误。发现的问题集中在 `NativeLevel` 接入后的抽象边界、内部零同步路径与文档/诊断一致性。

| # | 严重度 | 类别 | 摘要 | 状态 |
|---|---|---|---|---|
| 1 | 高 | 拦截器行为 | `LD_PRELOAD` 拦截器随默认契约静默切为无证明的 `NATIVE_LEVEL`，且无切换开关 | 已修（默认 `compat`，新增 `RESIDUUM_ACCURACY=compat\|level`，5090 Task 21/24/25 回归通过） |
| 2 | 中 | 诊断语义 | `NativeLevel` 仅抽样估算通过时，`contract_proved` 仍返回 `1` | 已修，[5090 回归通过](../../experiments/2026-12-29_review_fixes/summary.md) |
| 3 | 中 | 模型前提 | `NativeLevel` 文档未说明“独立零均值舍入误差”前提 | 已修 |
| 4 | 中 | 内部路径 | `FixedModuli` 零同步路径（`run_fixed_moduli`）未检测 `NaN`/`Inf` | 已修（显式声明仅限有限输入；`scan_exponents_cs` 增加可选 `nonfinite` 检测） |
| 5 | 低 | 接口注释 | `residuum_load_tuning` 头文件注释遗漏 `RESIDUUM_ACCURACY_NATIVE_LEVEL` | 已修 |
| 6 | 低 | 文档同步 | `docs/contracts.md` §5 仍写“三种契约”，与 §2 的四种契约不一致 | 已修 |
| 7 | 低 | 诊断数值 | `FixedPlan` 诊断的 `workspace_bytes` 漏算 staging buffer | 已修，[5090 回归通过](../../experiments/2026-12-29_review_fixes/summary.md) |

---

## 明细

### 1. 【高】拦截器静默切换为无证明的 `NATIVE_LEVEL`，且无切换开关
- **位置**：
  - [`include/residuum/contract.h`](../../include/residuum/contract.h)（`RESIDUUM_CONTRACT_INIT`）
  - [`src/interpose/cublas/interpose.cpp`](../../src/interpose/cublas/interpose.cpp)（`open_handle`）
  - [`src/interpose/host/host_blas.cpp`](../../src/interpose/host/host_blas.cpp)（`open_gpu`）
  - [`docs/interpose.md`](../interpose.md)、[`docs/host_blas.md`](../host_blas.md)
- **问题**：公开默认宏 `RESIDUUM_CONTRACT_INIT` 改为 `RESIDUUM_ACCURACY_NATIVE_LEVEL` 后，cuBLAS/cuTENSOR 与 CPU BLAS 两个 `LD_PRELOAD` 拦截器直接沿用该宏，导致拦截程序静默从严格证明（`NATIVE_COMPAT`）变为抽样估算（`NATIVE_LEVEL`），且没有环境变量可切回，与两份拦截器文档的“误差证明”承诺冲突。
- **建议**：明确拦截器默认契约；新增环境变量（如 `RESIDUUM_ACCURACY=compat|level`）并同步更新文档。

### 2. 【中】`NativeLevel` 仅抽样估算通过时，`contract_proved` 仍返回 `1`
- **位置**：
  - [`src/runtime/runtime.cu`](../../src/runtime/runtime.cu)（`diagnostics`）
  - [`include/residuum/runtime.h`](../../include/residuum/runtime.h)（`residuum_diagnostics::contract_proved`）
- **问题**：`NativeLevel` 明确为“估算，不是证明”，但 `diagnostics()` 对所有非 `Native` 的 `Emulated` 调用统一置 `proved = 1`，调用方无法通过 `residuum_get_diagnostics` 或 `residuum_get_plan_info` 区分本次调用是“抽样估算通过”还是“样本不可判后退回 `NativeCompat` 证明通过”。
- **建议**：仅在真正通过证明的路径（含 `NativeLevel` 退回 `NativeCompat` 的情况）将 `contract_proved` 置为 `1`，并在头文件注释中明确语义。

### 3. 【中】`NativeLevel` 文档未说明“独立零均值舍入误差”前提
- **位置**：
  - [`src/dispatcher/features/product_stats.cu`](../../src/dispatcher/features/product_stats.cu)（`error_sample_kernel`）
  - [`src/dispatcher/planner/contract_check.h`](../../src/dispatcher/planner/contract_check.h)（`NativeLevel` 分支）
  - [`docs/contracts.md`](../contracts.md)、[`include/residuum/contract.h`](../../include/residuum/contract.h)
- **问题**：方差估算模型假设量化舍入误差独立且零均值（RMS 随 $\sqrt{K}$ 增长）。对存在同号或相关舍入偏差的矩阵（如常量块、低秩、重复元素），即使在**抽样元素内部**，实际量化误差也可按 $K$ 线性累积，超过估算约 $\sqrt{K}$ 倍。当前文档仅提示“抽样之外的元素可能更差”。
- **建议**：在 `docs/contracts.md` 与 `include/residuum/contract.h` 中补充该统计假设及失效场景。

### 4. 【中】内部 `FixedModuli` 零同步路径未检测 `NaN`/`Inf`
- **位置**：
  - [`src/blas/gemm/dgemm.cu`](../../src/blas/gemm/dgemm.cu)（`Driver::run_fixed_moduli`）
  - [`src/dispatcher/features/scan_stats.cu`](../../src/dispatcher/features/scan_stats.cu)（`cs_add`）
- **问题**：`cs_add` 遇到 `Inf`/`NaN` 时直接 `return` 忽略，整条路径既不报 `NonFinite` 也不回退原生。
- **建议**：若继续限定为内部等模数基准路径，在 `Accuracy::FixedModuli` 与 `run_fixed_moduli` 注释中显式声明“要求输入有限”；如需通用化则补上非有限检测。

### 5. 【低】`residuum_load_tuning` 头文件注释与实现不一致
- **位置**：
  - [`include/residuum/runtime.h`](../../include/residuum/runtime.h)（`residuum_load_tuning`）
  - [`src/dispatcher/planner/tuning.cpp`](../../src/dispatcher/planner/tuning.cpp)（`small_problem`）
- **问题**：头文件注释仅提及 `RESIDUUM_ACCURACY_NATIVE_COMPAT`，实际实现通过 `proved(c)` 对 `RESIDUUM_ACCURACY_NATIVE_LEVEL` 同样生效（`docs/contracts.md` §4 已同步，头文件漏改）。
- **建议**：在 `include/residuum/runtime.h` 补全 `RESIDUUM_ACCURACY_NATIVE_LEVEL`。

### 6. 【低】`docs/contracts.md` §5 契约数量措辞过期
- **位置**：[`docs/contracts.md`](../contracts.md)（§5 复数）
- **问题**：仍写“三种契约对实部和虚部分别成立”，与 §2 的四种契约不一致。
- **建议**：改为说明 `NativeLevel` 在复数路径转用 `NativeCompat`，其余三种对实部、虚部分别成立。

### 7. 【低】`FixedPlan` 诊断上报的 `workspace_bytes` 漏算 staging buffer
- **位置**：[`src/blas/gemm/dgemm.cu`](../../src/blas/gemm/dgemm.cu)（`Driver::run_fixed`、`fixed_workspace`）
- **问题**：`run_fixed()` 调用 `allocate()` 将 `d.stages.workspace_bytes` 覆盖为 `w.bytes`，未计入 `fixed_workspace()` 中实际分配的 1–2 份 $M \times N \times 8$ staging buffer。
- **建议**：在 `run_fixed()` 的 `allocate()` 之后将 `d.stages.workspace_bytes` 更新为 `body`。

---

## 已核验无误的部分（备查）

- `NativeCompat` / `Bounded` / `FastFp64` 不等式与 `Up` 定向向上舍入（`contract_check.h`、`directed.h`）
- `row_merge_kernel` 分块 `l1`/`inf` 合并与 `Sink::ratio` 向上取整（`scan_stats.cu`、`product_stats.cu`、`stats.h`）
- `sum_length` 的 Hölder 缩减与 `plan_certify` / `guard_check` 校验（`contract_check.h`、`certify.cpp`、`guard.cu`）
- 离群分离 `split_fits` 与 256 位补码累加防溢出（`accumulate.h`、`outlier_pack.cu`）
- 逐元素修补 `pair_repairable` 与 256 路并行 Dot2 误差及次正规下溢边界（`repair.cu`、`ADR-0013`）
- 沿 K 切段 `PartialSum` 的 `kPartialError = -80` 扣除（`partial.h`、`dgemm.cu`、`ADR-0017`）
- 复数 2M 高斯素数路径的契约与位宽界（`planner.cpp`、`gaussian.cu`）
- `df64` 离线绝对误差界与头文件实现一致性（`tools/reference/df64_bounds.py`、`include/residuum/df64.cuh`）
