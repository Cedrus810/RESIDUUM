# 测试矩阵：设计稿 v0.1 §7.2 逐条对应

更新于 2026-12-23（加复数）。`matrix` = [test_matrix.cu](test_matrix.cu)，`planner` = [test_planner.cpp](test_planner.cpp)，其余测试在 `tests/gpu/`、`tests/abi/`、`tests/integer_oracle/`。原始日志在 [m2_gates/raw](../../experiments/2026-12-22_m2_gates/raw/)。

`matrix` 的做法：19 种数据 × 20 种形状 × 3 种契约（`Bounded` 测两组容差）。|T − AB| 用精确定点累加器算（[exact_acc.h](../common/exact_acc.h)，CPU 测试 `exact_acc` 用 GMP 核对过），再和契约承诺的界加 ½ulp 比较。≤ 256³ 逐元素，更大的抽 1024 个元素，**抽样只证明样本**。

## 数据

| 设计稿条目 | 测试 | 状态 |
|---|---|---|
| 均匀 [-1,1)、HPL 类、正态 | `matrix`、`planner` | 通过 |
| phi = 0.5 / 1 / 2 / 3 / 4 | `matrix`、`planner` | 通过。公式 `(U−0.5)·exp(phi·N)` 与 GEMMul8 v3.5.8 `test/common/make_matrix.hpp` 相同，随机数序列不同 |
| 稀疏、行列尺度不均、强消去、秩 1 | `matrix`、`planner` | 通过 |
| exact ties、零分母、最小正规数、次正规数、接近上溢 | `matrix`、`planner` | 通过 |
| 少数元素远小于其余、整块为零（`rare`，修补路径） | `matrix`、`planner`、`test_contract` | 通过。`rare tiny` 的乘积会下溢，按设计走原生 |
| 分块大小悬殊、远离对角线急剧变小（`blocks`、`band`，K 分段路径） | `matrix`、`test_contract`、`partial` | 通过。`band` 太窄时按设计走原生 |
| signed zero | `matrix`（`zero`：A 有 +0 行，B 有 −0 列）；α、β 的 ±0：`test_epilogue`、`test_api` | 通过 |
| NaN、Inf（A、B） | `test_contract`、`test_fallback`、`test_batched`、`test_runtime` | 通过 |
| α、β 的零值与 NaN/Inf | `test_epilogue`、`test_api` | 通过 |

## 形状

| 设计稿条目 | 测试 | 状态 |
|---|---|---|
| 方阵 128–8192 | `matrix`（128、256、1024、2048、4096、8192） | 通过 |
| 方阵 16384 | 只有 `bench_contract` 的抽样误差（`uniform`、`phi=2`） | **没有契约测试**：主机端生成数据和核对太慢 |
| skinny K = 16 / 32 / 64 / 128 / 256 / 512 | `matrix`（M = N = 4096） | 通过 |
| 矩形 | `matrix`（8192×1024×4096、1024×8192×4096） | 通过 |
| 非整 tile | `matrix`（33×65×64、129×127×130）、`test_dgemm_shapes`、`test_modgemm_tma` | 通过 |
| 大 K 分块 | `test_modgemm`（K 到 266240）、`test_modgemm_tma`、`test_runtime`（K 分段） | 通过 |
| batch、stride | `test_batched` | 通过 |
| 转置 | `matrix`（≤ 256³：4 种 × 4 组 α/β；更大：NN 和 TT）、`test_dgemm_shapes` | 通过 |
| ld、非对齐指针、padding、canary | `test_dgemm_shapes`、`matrix`（≤ 256³） | 通过 |

## RNS

| 设计稿条目 | 测试 | 状态 |
|---|---|---|
| 每模边界、负数余数 | `rns_crt`、`test_encode`、`test_modgemm` | 通过 |
| ±P/2 邻域、跨 limb 进位、随机大整数 | `rns_crt`（23 套基，P/2 两侧各 2000 个整数） | 通过 |
| P 不足时拒绝计划 | `planner`、`test_contract` | 通过 |
| 额外模数故障注入 | `rns_crt`、`test_arithmetic.py` | CPU 上通过。GPU 路径没有冗余模数，不适用 |

## Runtime

| 设计稿条目 | 测试 | 状态 |
|---|---|---|
| workspace 不足、显存耗尽 | `test_contract`、`test_fallback` | 通过 |
| 并发 stream、多线程、句柄生命周期 | `test_runtime` | 通过 |
| graph 捕获与重放 | `test_runtime`、`test_api` | 通过 |
| 设备端标量 | `test_api`、`test_runtime` | 通过 |
| 原生回退 | `test_fallback`、`matrix`、`test_batched` | 通过，与 cuBLAS 逐位一致 |
| 小问题走原生 | `planner`、`test_batched`、`test_api` | 通过，与 cuBLAS 逐位一致 |
| 不修改未使用的 C 三角区域 | 无 | 不适用于 DGEMM，属于 SYRK（Task 28） |
| 错误状态 | `test_dgemm_shapes`、`test_api` | 通过 |

## 复数（`residuum_zgemm`）

`test_zgemm` = [test_zgemm.cu](../gpu/test_zgemm.cu)。参考值由精确累加器对四个实数乘积直接求和，不经过展开。

| 条目 | 测试 | 状态 |
|---|---|---|
| N / T / C 共 9 种组合 × 5 种形状 × phi = 0、2、4，2M 和 4M 各一次 | `test_zgemm` | 通过，逐元素或每 5 个抽 1 个 |
| 2M 与 4M 同位数时逐位一致 | `test_zgemm` 对 CPU 参考；`test_gaussian.py` 用精确整数 | 通过 |
| 复数扫描的统计量 | `test_zgemm`，与主机规格逐字段比较 | 通过（5090、2080 Ti） |
| 复数 α、β，只缩放 C，C 的 padding | `test_zgemm` | 通过，与锁定的运算顺序逐位一致 |
| NaN / Inf、证明不了、非法参数 | `test_zgemm` | 通过，回退与 cuBLAS 逐位一致，不回退时 C 不变 |
| 工作区不足 | `test_zgemm` | 通过 |
| 实部虚部强消去 | `test_zgemm` | 通过 |
| 设备端标量、另一条 stream | `test_zgemm`（C 接口） | 通过 |
| 拦截 `cublasZgemm`、`cublasGemmEx` | `tests/interpose/` | 通过（5090） |
| 19 种数据 × 3 组转置 × 4 种契约，2M 和 4M | `matrix`（`test_matrix complex`，≤ 128³ 逐元素） | 通过（5090，1788 行走模拟路径） |
| ≥ 2048 的形状 | 只有基准程序的抽样误差 | **没有契约测试** |
| graph、`FixedPlan`、批量、预编码 | 无 | 不支持 |

## 三层验证

| 层 | 状态 |
|---|---|
| Operator | 上面各表 |
| Solver | 未开始（M5） |
| Integration | 拦截器和 CPU 端接入的测试；应用只有 gpu4pyscf 的 DF-MP2（M3） |
