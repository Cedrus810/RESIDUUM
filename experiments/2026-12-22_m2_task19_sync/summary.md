# M2 Task 19（SyncPlan 部分）· 原生回退与分块 · 2026-12-22

接着 [Task 18](../2026-12-22_m2_task18/summary.md) 做。B 册 Task 19 的七项里，这次完成第 1 项（Path C）、第 2 项的 `SyncPlan`、第 4 项的 M/N 分块（B 册默认的 streaming 方式）。**平台：** `gpu-host` RTX 5090，驱动 620.70.10，nvcc 13.4.92，[build.sh](build.sh)。

## 1. 交付

- `src/kernels/native/cublas_native.{h,cu}`：专用 cuBLAS handle，math mode 显式设为 `CUBLAS_DEFAULT_MATH`，不动调用方的 handle。
- `DgemmPlan::native`：planner 判 Native 时整次调用走原生；为空时仍返回 `NonFinite` / `PlanRejected`。决定总在第一次写 C 之前。
- `KernelPlan` 新增 `block_m`、`block_n`（序列化版本 2），`plan_blocks` 按 workspace 上限把 M/N 减半分块，K 完整保留，所有块共用同一组指数。
- 显存不足时预算减半重试，连一个 128×128 块都放不下才走原生。
- planner 不再选 V1（实测各尺寸都慢于 V0，GC22）；`DgemmPlan::variant = V1` 可强制指定，供测试和消融用。

## 2. 验证

| 项 | 结果 | 日志 |
|---|---|---|
| 原生回退与直接调用原生逐位相同（NaN/Inf、不可证、workspace；4 ops × 3 组 α/β） | 36 例 | [test_fallback.log](raw/test_fallback.log) |
| 分块与不分块逐位相同（V0/V1、4 ops，最多 25 块） | 24 个问题 × 2–3 种上限 | 同上 |
| 真实耗尽显存 | 降级为 768×768 块，结果逐位相同，前后空闲显存相同 | 同上 |
| 回归 `test_contract`、`test_dgemm_shapes`、`test_epilogue`、`test_v0` | 全部通过 | `raw/` 同名日志 |
| memcheck（`test_fallback`、`test_contract` 子集） | 0 errors | `raw/memcheck_*.log` |
| CPU 回归 | 12/12（`epilogue_bound` 拆成 4 份并行，仍是 949,399 个元素） | [ctest_cpu.log](raw/ctest_cpu.log) |

过程中修掉一个驱动错误：强制 V1 时，workspace 上限先按 V0 的大小判断，V0 放不下就误判为原生。

## 3. 未做

`FixedPlan`、跨 stream 的 workspace pool、`PreparedMatrix`、`get_plan_info` / `get_diagnostics`、K 方向 panel streaming、多线程多 stream 测试。
