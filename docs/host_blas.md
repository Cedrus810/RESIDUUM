# CPU 端 CBLAS / Fortran 接入

让已经编译好的 CPU 程序（numpy、Fortran 程序等）不改代码就能用 GPU 算大矩阵乘。代码在 [src/interpose/host](../src/interpose/host/host_blas.cpp)。

```sh
OPENBLAS_NUM_THREADS=24 \
LD_PRELOAD=/路径/libresiduum_blas_lp64.so RESIDUUM_HOST=1 \
RESIDUUM_HOST_TUNING=/路径/host_285k_rtx5090.txt ./程序
```

`libresiduum.so` 要和它在同一目录。

## 选哪个库

| 库 | 整数 | 接管的函数 |
|---|---|---|
| `libresiduum_blas_lp64.so` | 32 位（最常见） | `cblas_dgemm`、`dgemm_`，以及 numpy 自带 OpenBLAS 的 `scipy_` 前缀版本 |
| `libresiduum_blas_ilp64.so` | 64 位 | `cblas_dgemm_64`、`cblas_dgemm64_`、`dgemm_64_`，以及 `scipy_` 前缀版本 |

两个库的函数名没有交集，挂错了只是不起作用，不会算错。**不带 `64` 后缀的 64 位 BLAS（如 MKL ILP64）名字和 32 位的相同，不能挂 `lp64`。**

## 环境变量

| 变量 | 作用 |
|---|---|
| `RESIDUUM_HOST=1` | 打开。没有它，每个调用原样转给原来的 BLAS |
| `RESIDUUM_HOST_TUNING=文件` | 实测的盈亏数据。**没有它就全部留在 CPU** |
| `RESIDUUM_HOST_LOG=文件` | 每次调用一行 JSON：形状、谁算的、原因、模数、上传 / 计算 / 下载时间 |
| `RESIDUUM_HOST_BLAS=文件` | 指定原来的 BLAS 库。一般不用设，会自动找 |
| `RESIDUUM_WORKSPACE_MB=数字` | 每次调用最多用多少显存做工作区 |
| `RESIDUUM_ACCURACY=compat`、`level` | 精度契约，默认 `compat`（严格证明 `RESIDUUM_ACCURACY_NATIVE_COMPAT`）；设为 `level` 切到抽样估算 `RESIDUUM_ACCURACY_NATIVE_LEVEL` |
| `RESIDUUM_HOST_PIPELINE=线程数:列数` | **试验，默认关。** C 按这么多列分块，经 pinned 缓冲区传输，上传、计算、下载同时进行；每个方向用这么多线程拷贝。两个数都要自己给。5090 + 285K 上 `8:2048` 使 8192³ 从 122 ms 降到 75 ms，[实测](../experiments/2026-12-23_checklist/summary.md)；线程太少会更慢 |
| `RESIDUUM_HOST_FORCE=1` | 测试和测量用：不看盈亏数据，能上 GPU 就上 |

## 盈亏数据

只对一种组合有效：GPU 型号、本库版本、CPU 型号、BLAS 库文件名、线程数。任何一项不符就整份忽略，并在 stderr 说明。线程数取 `OPENBLAS_NUM_THREADS`、`MKL_NUM_THREADS`、`OMP_NUM_THREADS` 里第一个设了的，都没设就取可用的 CPU 数；程序自己改线程数，这里看不到。

已有：[host_285k_rtx5090.txt](../tools/autotune/data/host_285k_rtx5090.txt)（numpy 自带的 OpenBLAS，24 线程）。别的机器用 [benchmarks/host/run.sh](../benchmarks/host/run.sh) 重测，约 1 分钟，GPU 要空闲；拟合需要 numpy。

## 什么时候留在 CPU

- 按盈亏数据 CPU 更快。
- 含 NaN / Inf，或误差证明不了。这时已经付了上传的时间。
- α = 0、空矩阵、非法参数：语义和报错以原来的 BLAS 为准。
- 没有受支持的 GPU、显存不够、fork 出来的子进程。

默认使用严格证明契约 `NativeCompat`（见 [contracts](contracts.md)），可通过 `RESIDUUM_ACCURACY=level` 切换为 `NativeLevel`。留在 CPU 的调用和不挂这个库逐位一致。

## 注意

- 结果先在显存里算完，再写回 C。写回之前出任何问题，C 都没动过，由 CPU 重算。写回途中 GPU 出错：β = 0 时由 CPU 重算；β ≠ 0 时旧的 C 已经丢了，BLAS 又没有报错的途径，所以直接终止程序。
- 开 `RESIDUUM_HOST_PIPELINE` 时每块单独证明、单独写回。某一块证明不了，只有那一块交给原来的 BLAS；全部证明不了才整次交回。分块后模数按块选，结果的最后几位可能和不分块不同，但误差保证一样。盈亏数据不是按这种方式测的，要重测。
- 第一次上 GPU 的调用要初始化 CUDA，会多花几百毫秒。小矩阵不会触发。
- 多个线程同时调用时在 GPU 上排队。
- 显存用过就留着，下次复用。
- 静态链接 BLAS 的程序拦不到。
- 只管 `dgemm`。numpy 的 `A @ A.T` 走 `dsyrk`，不经过这里。

## 测试

[tests/host_blas](../tests/host_blas/test.sh)：两种 ABI × 行主序 / 列主序 / Fortran × 9 种转置 × 4 组 α/β × 3 种形状，每次核对是谁算的、误差、填充有没有被改；另有 NaN、Inf、不可证、非法参数、8 线程、挂错库、数据文件不符。5090 和 2080 Ti（只走 CPU）上都通过。
