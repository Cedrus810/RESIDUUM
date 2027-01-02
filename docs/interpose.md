# LD_PRELOAD 拦截器

`libresiduum_interpose.so` 让已经编译好的程序在不改代码的情况下用上 RESIDUUM：程序照常调用 cuBLAS 的双精度矩阵乘，拦截器决定交给 RESIDUUM 还是 cuBLAS。代码在 [interpose.cpp](../src/interpose/cublas/interpose.cpp)。

```sh
LD_PRELOAD=/路径/libresiduum_interpose.so RESIDUUM_INTERPOSE=1 \
RESIDUUM_TUNING=/路径/rtx5090.txt ./程序
```

`libresiduum.so` 要和它在同一目录。

## 环境变量

| 变量 | 作用 |
|---|---|
| `RESIDUUM_INTERPOSE=1` | 打开。没有它，每个调用原样转给 cuBLAS |
| `RESIDUUM_TUNING=文件` | 小矩阵走原生的实测数据（`tools/autotune/data/`）。**建议总是设**：不设时小矩阵也会走 RESIDUUM，比原生慢 |
| `RESIDUUM_WORKSPACE_MB=数字` | 每次调用最多用多少显存，默认不限。放不下时分块，结果不变 |
| `RESIDUUM_BUDGET=performance`、`balanced`、`background` | 一次占用多少 GPU，结果逐位不变，见 [contracts](contracts.md) §4。GPU 同时带桌面或别的程序时用 `background` |
| `RESIDUUM_ACCURACY=compat`、`level` | 精度契约，默认 `compat`（严格证明 `RESIDUUM_ACCURACY_NATIVE_COMPAT`）；设为 `level` 切到抽样估算 `RESIDUUM_ACCURACY_NATIVE_LEVEL` |
| `RESIDUUM_INTERPOSE_LOG=文件` | 每次调用追加一行 JSON：形状、选路、原因、模数。不等待 GPU |
| `RESIDUUM_INTERPOSE_TIMES=1` | 日志里再加一项 `ms`：扫描、同步、下界、编码、模乘、还原、原生和总时间（GPU 事件，毫秒）。**每次调用都会等 GPU 做完**，只用来分析，不要拿这次运行比速度。直接交给 cuBLAS 的调用没有时间 |
| `RESIDUUM_INTERPOSE_SAVE=目录` | 把实际相乘的 A、B 存成 `call<序号>.bin`，给 [check_saved](../benchmarks/gemm/check_saved.cu) 离线核对误差。会等 GPU 并写盘，不要拿这次运行比速度。批量调用只存第一个成员，复数调用不存 |
| `RESIDUUM_INTERPOSE_SAVE_GB=数字` | 总共最多存多少 GB。**不设就不存**；剩余额度放不下的调用跳过，后面更小的照存 |
| `RESIDUUM_INTERPOSE_SAVE_EVERY=数字` | 每隔几次调用存一次，默认每次都存 |
| `RESIDUUM_INTERPOSE_CIRCUIT=0` | 关掉熔断器，默认开，见下面「熔断器」 |
| `RESIDUUM_INTERPOSE_REFUSE=1` | 测试用：RESIDUUM 完成证明后拒绝执行，结果全部来自 cuBLAS |

## 拦截哪些

- `cublasDgemm_v2`、`cublasDgemm_v2_64`。
- `cublasGemmEx`、`cublasGemmEx_64`，只管 A、B、C 都是 FP64、计算类型是 `CUBLAS_COMPUTE_64F` 的调用。CuPy 的 `@`、`dot` 走这里。
- `cublasZgemm_v2`、`cublasZgemm_v2_64`，以及 `cublasGemmEx`（含 `_64`）里 A、B、C 都是 `CUDA_C_64F`、计算类型 `CUBLAS_COMPUTE_64F` 的调用。日志里多一项 `"type":"z"`。
- 等步长批量（只有实数）：`cublasDgemmStridedBatched`、`cublasGemmStridedBatchedEx` 和它们的 `_64` 版本，条件同上。CuPy 的 `einsum` 走这里。批大小为 1 时按单次乘法处理。
- `cublasDestroy_v2` 也拦，只用来释放自己的资源。
- 符号带版本标记 `libcublas.so.13`。链接 cuBLAS 12 或更早版本的程序不受影响。
- cuTENSOR 2 的 `cutensorContract`：双精度实数、能摊平成一次矩阵乘或一个等步长批量的收缩（[flatten.h](../src/interpose/cutensor/flatten.h)）。日志里是 `"type":"tensor"`。证明不了或预计不划算的还给 cuTENSOR。工作区默认最多 512 MB，设了 `RESIDUUM_WORKSPACE_MB` 就用那个值。
- 指针数组批量（`cublasDgemmBatched`）、复数批量、`cublasZgemm3m`、cuBLASLt 不拦。

## 什么时候原样交给 cuBLAS

- 调用者的句柄里有不认识或读不出的状态。
- 调用者要求 cuBLAS 自己模拟（math mode 或 `CUBLAS_EMULATE_DOUBLE_PRECISION`）、要求 pedantic、限制了 SM 数量。
- 正在 graph capture。
- α = 0、空矩阵、非法参数：状态码和语义以 cuBLAS 为准。
- RESIDUUM 拒绝了这次调用。拒绝发生在写 C 之前。

输入含 NaN/Inf，或误差证明不了时，由 RESIDUUM 内部调用原生 cuBLAS。

**例外**：CUDA 执行失败且 β ≠ 0 时返回 `CUBLAS_STATUS_EXECUTION_FAILED`，不重算。这时 C 可能已经写了一部分，重算会把 β 乘两次。

## 熔断器

有些程序反复提交同一类证明不了的乘法，每次都白做一遍证明。熔断器按形状归类（M、N、K 各除以 128 取整，加上批大小、转置、是否复数、是否来自 cuTENSOR），整个进程共用：

- 同一类连续 3 次证明不了，接下来 8 次直接交给 cuBLAS（或 cuTENSOR），日志里的原因是 `circuit breaker`。之后再试一次，还是证明不了就跳过 16、32、最多 64 次。
- 证明成功一次就清零。
- 跳过的调用结果就是原生的。同一类里本来能证明的也会被跳过，那些调用没有误差保证。
- 设了 `RESIDUUM_INTERPOSE_REFUSE` 或 `RESIDUUM_INTERPOSE_SAVE` 时自动关闭。

16 H2O 的密度拟合 B3LYP：证明不了的次数 4444 → 204，SCF 10.54 → 8.65 秒（[记录第 5 节](../experiments/2026-12-24_track_n/summary.md)）。

## 和直接调用 cuBLAS 的差别

- 每次调用会等一次 GPU（读统计量）。原生 `cublasDgemm` 不等。如果程序在提交 DGEMM 之后才去触发它前面的工作（例如 host 回调等主线程），会死锁。
- 会额外占显存。两个 8192² 的矩阵相乘约需几个 GB。
- 只读调用者的句柄，不调用任何 setter。
- 静态链接 cuBLAS 的程序拦不到，也不受影响。
- 程序自带另一份同名 `libcublas.so.13` 时，预加载会让它改用系统搜索路径上先找到的那一份。需要指定时设 `LD_LIBRARY_PATH`。

## 测试

[tests/interpose/test.sh](../tests/interpose/test.sh) 用一个普通 cuBLAS 程序（[client.cpp](../tests/interpose/client.cpp)）对比预加载前后的结果。

## 实测

gpu4pyscf，16 个水分子，def2-TZVPP，能量不变：

| | 原生 s | 只拦 cuBLAS s | 加拦 cuTENSOR s |
|---|---|---|---|
| DF-MP2 | 10.88 | 3.53 | 3.25 |
| DF-HF 的 SCF | 6.53 | 5.43 | 3.88 |

适合大部分时间花在大矩阵乘上的程序。见 [cuBLAS](../experiments/2026-12-22_m3_interpose/summary.md)、[cuTENSOR](../experiments/2026-12-24_track_n/summary.md)。
