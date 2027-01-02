# 数值契约与支持域

`dgemm`（[dgemm.h](../src/blas/gemm/dgemm.h)）的契约模式。公开的 C 类型在 [contract.h](../include/residuum/contract.h)，内部类型在 [planner/contract.h](../src/dispatcher/planner/contract.h)，认证代码在 [certify.cpp](../src/dispatcher/planner/certify.cpp)。C 接口见 [blas.h](../include/residuum/blas.h) 和 [runtime.h](../include/residuum/runtime.h)，ABI 尚未宣布稳定。

## 1. 记号

- D = α·op(A)·op(B) + β·C。T 是乘积 op(A)·op(B) 舍入一次的结果。
- u = 2⁻⁵³，S = |op(A)|·|op(B)|（逐元素）。
- `bound_ij`：量化误差界，A 册 L10；用离群分离时另加截断项，见 [ADR-0012](adr/0012-outlier-split.md)。
- 任何通过认证的计划都满足 |T − op(A)op(B)| ≤ `bound_ij` + ½ulp(T)。上溢为 Inf 的元素除外。

## 2. 四种契约

| 契约 | 保证 | 来源 |
|---|---|---|
| `NativeLevel`（公开接口的默认，2026-12-28） | 在最多 128×128 个抽样元素上，在**独立、零均值舍入误差**假设（RMS 随 √K 增长）下估算的量化误差都不比原生 DGEMM 大。**估算，不是证明**：抽样之外的元素可能更差；对存在同号或相关舍入偏差的矩阵（如常量块、低秩、重复元素），即使在抽样元素内部，实际误差也可按 K 线性累积，超过估算约 √K 倍 | 用户 2026-12-28：「和fp64 原生精度 打」，[记录](../experiments/2026-12-28_two_fights/summary.md) |
| `NativeCompat` | `bound_ij ≤ u·S_ij` | U1，用户 2026-12-22 从「全部 exact」放宽，系数定为 1 |
| `Bounded` | `bound_ij ≤ atol + rtol·‖A_i‖₁·‖B_j‖∞` | U3，B 册默认 |
| `FastFp64` | `bound_ij ≤ 1e-14·‖A_i‖∞·‖B_j‖∞` | U2，B 册默认 |

- `residuum_get_diagnostics` 分开报告：`contract_proved` 是对每个元素都已证明，`contract_estimated` 是只通过抽样估算；都为 0 时，C 是原生结果或没有改动。
- `NativeLevel` 的样本判断不了时（有抽样元素的 S 为 0 或极小、所有基都不够），以及复数、批量和预编码，都改用 `NativeCompat`。内部的 `Contract{}` 默认值仍是 `NativeCompat`。
- `NativeCompat` 比原生 FP64 的理论界 γ_K·S 严约 K 倍，实测比原生准 28–102 倍。它约束的是以 S 归一的误差，不约束 ULP：正负抵消严重的元素，ULP 误差可以大于 1。
- `FastFp64` 是范数口径。动态范围越宽越容易通过，但小元素可能很不准：`phi=4` 实测以 S 归一的误差到 7.7e-10。不要拿它和 cuBLAS 模拟比同精度。
- 认证只会把可证的判成不可证，不会反过来。

## 3. 怎么证明 `NativeCompat`

按顺序尝试，前一步成立就停：

1. **全部 exact**：每行每列都能无误差量化，界为 0。只看一遍扫描的统计量。
2. **下界平面**：1–3 个 INT8 GEMM 给出 S 的严格下界，再检查不等式。只在可能省下至少两个模数时启动。
3. **离群分离**：每行/列剥离最多 4 个最大的元素，乘积用整数精确累加。统计量显示大元素很少相遇时，这一步排在第 2 步前面。
4. **逐元素证明和修补**：前几步都不成立时，逐个元素检查；剩下的少数元素（不超过 MN/256 + 64）用补偿点积直接算，见 [ADR-0013](adr/0013-element-repair.md)。离群分离先做时，这一步也排在第 2 步前面，之后还会再试一次。
5. **沿 K 切段**：每段用自己的缩放分别证明，证明不了的段再对半切，结果用整数相加，只舍入一次，见 [ADR-0017](adr/0017-scaled-panels.md)。
6. **原生**：都不成立，或输入含 NaN/Inf 时，整次调用交给专用 cuBLAS handle。没有提供 handle 则返回 `PlanRejected` / `NonFinite`，C 不变。

## 4. 支持域

- NN / NT / TN / TT，列主序，任意 ld，α 和 β 任意（含 NaN、Inf，按字面运算）。M、N、K < 2³¹。
- 只加速 SM120（实测 RTX 5090）。其他架构在启动任何内核之前就整次交给原生；没有原生句柄时返回错误，预编码（prepare）返回 NotSupported。
- `workspace_limit` 只管工作区，不含行列统计；统计占用由诊断的 `statistics_bytes` 报告。
- `workspace_limit` 或显存不足时按 M/N 分块，结果逐位不变。放不下一个 128×128 块时改为 K 分段，再不行走原生。
- `FixedPlan`：设备端用同一判据认证。证明失败时提交原生结果；关闭原生时 C 不变，由诊断接口报告。
- M、N、K 都 ≥ 16384 时用 1 层 Strassen（模环上精确，结果逐位不变），工作区约为 1.75 倍；超过 `workspace_limit` 或显存不足时，先把模数分两组、三组依次算，再退回普通路径，最后分块。
- 三档 budget（`residuum_set_budget`，拦截器用 `RESIDUUM_BUDGET`）只改分块，结果逐位不变：`PERFORMANCE`（默认）不限；`BALANCED` 不用 Strassen，C 每块最大 8192×8192；`BACKGROUND` 每块最大 4096×4096、K 每段最大 16384，最长的内核约 16 ms，短于 60 Hz 的一帧。CUDA 没有低于默认的 stream 优先级，所以不靠优先级。原生回退、批量、预编码、`FixedPlan` 和复数 2M 不受限制。
- 小问题规则（默认关闭）：用 `residuum_load_tuning` 加载实测数据后，预计原生更快的调用在扫描之前就交给原生。只对 `NativeCompat` 和 `NativeLevel` 生效，这时的误差是原生 DGEMM 的误差（理论界 γ_K·S），不是 `u·S`。
- 批量调用：契约对每个成员分别成立；任一成员不可证或含 NaN/Inf 时整批走原生。
- 同版本、同架构、同输入、同契约、同一份调优数据，结果逐位可复现，与调用历史无关。例外：`workspace_limit` 太小或显存不足时下界平面无法启动，可能换计划。

## 5. 复数

`residuum_zgemm` 化成一次 2M×N×2K 的实数乘法（[ADR-0014](adr/0014-zgemm-one-real-product.md)）。`NativeLevel` 在复数路径转用 `NativeCompat`；其余三种契约（`NativeCompat`、`Bounded`、`FastFp64`）对实部和虚部分别成立，S 换成：

- 实部：|Re A||Re B| + |Im A||Im B|
- 虚部：|Re A||Im B| + |Im A||Re B|

op 可以是 N、T、C（共轭转置）。证明不了或含 NaN/Inf 时整次走原生 ZGEMM。工作区另含展开后的操作数：选计划时总是按要用它们预留 `workspace_limit`，实际用到才分配，诊断里报的是实际用量。能用时走 2M（[ADR-0015](adr/0015-zgemm-2m.md)），工作区不够会换回 4M，这时最后几位可能不同。不支持 `FixedPlan`、预编码、批量和 graph 捕获。

## 6. 限制

- α/β 的 epilogue 用原生 FP64，误差另计。T 落入次正规或上溢后再乘很大或很小的 α，结果可能与原生不同。
- `Bounded` 要求相对项或绝对项单独成立，不合并计算，可能偏保守。
- 会退回原生的例子：单个 2⁶⁰⁰ 的元素，证明不了的元素太多，或者这些元素的乘积会下溢。`FixedPlan` 和批量调用没有第 4、5 步，不 exact 的块对角矩阵在这些接口上也退回原生。预编码证明不了时改从原矩阵重算，那时有，契约仍是 `NativeCompat`。逐元素证明、修补和沿 K 切段的计划只对当时的数据成立，不能用 `residuum_get_plan` 导出。
