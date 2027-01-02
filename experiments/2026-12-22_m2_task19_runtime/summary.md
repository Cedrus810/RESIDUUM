# M2 Task 19 剩余部分 · 运行时 · gpu-host RTX 5090 · 2026-12-22

接着 [SyncPlan 部分](../2026-12-22_m2_task19_sync/summary.md)。驱动 620.70.10，nvcc 13.4.92，cuBLAS 13.8.0。[build.sh](build.sh)、[verify.sh](verify.sh)。

## 1. 交付

- `src/runtime/runtime.{h,cu}`：句柄（专用原生 cuBLAS 句柄、计划缓存、workspace 池）、`prepare` / `release` / `prepared_validate`、`plan_info`（不等待）、`diagnostics`（只等这一次调用）、`reserve`（graph 用）。
- `FixedPlan`：主机不同步。设备端用与 host 同一份 `contract_check.h` 认证，结果先写暂存区，由一个内核唯一提交。
- `PreparedMatrix`：编码平面、指数、范数只算一次。位数在 prepare 时固定，另一侧取剩余位数。证明不了就从原矩阵重算。
- K 分段：逐段编码、余数累加，最后一次 CRT。
- 驱动重构成 `Driver`，三种模式共用 `execute`。分段计时改用事件，不再逐段同步。`KernelPlan` 版本 5。

**与 B 册不同的一处**：B 册要求 `FixedPlan` 每次都执行原生分支。保留为默认，另加 `allow_native = false`：不跑原生，证明失败时 C 不变、`Diagnostics::proved = 0`。原因是原生太慢，见 §2。

## 2. 耗时（默认契约，相对 SyncPlan 的时间）

逐次交替测量，30 对的中位数（[pairs.log](raw/pairs.log)）：

| | 2048 uniform | 4096 uniform | 4096 normal | 8192 uniform | 8192 normal |
|---|---|---|---|---|---|
| FixedPlan，不带原生 | +0.3% | +3.4% | +2.5% | +2.1% | +2.0% |
| prepared A | −17.1% | −10.4% | −9.5% | −7.2% | −5.8% |
| prepared A 和 B | −31.8% | −20.2% | −18.5% | 未测成（超时） | −11.2% |

- `FixedPlan` 带原生分支：4096 要 87 ms，8192 要 678 ms，约为 SyncPlan 的 20 倍，时间几乎全在原生。
- prepared 在 8192 上不用 Strassen，收益因此变小。

K 分段与 M/N 分块，同一显存上限（ms，[bench.log](raw/bench.log)，非交替测量）：

| N，uniform | 分成几段 | K 分段 | M/N 分块 |
|---|---|---|---|
| 4096 | 2 / 4 / 8 | 5.62 / 7.74 / 11.91 | 4.68 / 4.79 / 4.79 |
| 8192 | 2 / 4 / 8 | 34.8 / 42.8 / 59.1 | 31.3 / 31.3 / 31.4 |

**M/N 分块保持默认。** 方阵上 K 分段更慢，也不更省显存（要多存一份余数）。只有 M/N 减到 128×128 还放不下时，才自动用 K 分段。

## 3. 验证

| 项 | 结果 |
|---|---|
| [test_runtime](raw/test_runtime.log) `FixedPlan` | 256 次可证 == SyncPlan；256 次不可证（宽动态范围、NaN、Inf）== 原生或 C 不变 |
| 主机不等待 | stream 被堵住 500 ms 时，调用 0.08 ms 返回；`destroy` 会等待在途调用 |
| `PreparedMatrix` | 80 次乘积（A、B、两者，含 FixedPlan）== CPU 参考；48 次误用被拒绝 |
| 并发 | 一个句柄两个 stream 交替 50 次；两线程两句柄各 200 次 |
| graph | 捕获一次，换数据重放 10 次；SyncPlan 在捕获中返回 NotSupported |
| K 分段 | 形状 512 例、ld 336 例、α/β 160 例、23 套基、契约模式 169 例；1024×1024×4096、4096×4096×1024、128×128×524288 与不分段逐位相同 |
| 回归 6 项、memcheck 3 项 | 全部通过，0 errors；单独运行时显存无泄漏 |
| CPU | 12/12，planner 的 ASan/UBSan 无报告 |

测试抓到并修掉一个错误：`scan_split` 会清掉「含 NaN/Inf」标记，带离群分离的 `FixedPlan` 因此把 Inf 数据判成已证明。`SyncPlan` 在分离之前就已判断，不受影响。

## 4. 限制

- `prepare` 默认按「另一侧数据分布相似」选位数。另一侧动态范围大得多时会退回原矩阵重算。需要离群分离的数据（`phi=4`）不能 prepare，返回 `PlanRejected`。
- prepared 对象仍要求源矩阵有效且不变：默认契约的证明要读它。
- 默认契约下，下界窗口每次都重算（8192 `normal` 约 2.5 ms），没有随 prepared 缓存。
- 没做：可选的 `cudaMallocAsync`。
