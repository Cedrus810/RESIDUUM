# 基准协议

2026-12-23。A 册 Task 8 的交付物，落实 E2（报告格式）和 E3（机时）。

这份协议之后的性能数字都按它测。之前的表保留原口径，不改数字，也不和新数据混在一张表里。

## 1. 比什么

| 方法 | 设置 | 说明 |
|---|---|---|
| RESIDUUM | 默认契约 `NativeCompat`，自动选模数 | 不手工指定模数。合成矩阵不加载小问题数据，应用里加载 |
| cuBLAS 原生 | `cublasSetMathMode(CUBLAS_DEFAULT_MATH)` | |
| cuBLAS 模拟 | `CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH` + `CUBLAS_EMULATION_STRATEGY_EAGER`，尾数控制保持默认（动态） | 不设 `CUBLAS_FIXEDPOINT_EMULATION_MANTISSA_BIT_COUNT`，它会改成固定位数 |
| GEMMul8 · 事后最优 | 扫 INT8 14–20 模、FP8 10–15 模，fast 和 accurate，取满足 §2 的最快一个 | 知道误差之后才挑，对 GEMMul8 最有利 |
| GEMMul8 · 固定设置 | 实数 INT8 15 模 fast，复数 INT8 16 模 fast | 它的 README 对 FP64 建议实数 14 或 15、复数 15 或 16，并注明不是精度保证。各取两者中更准的 |

- 两行 GEMMul8 都要报。只报第一行，看不出调用者事先不知道该选几；只报第二行，对它不公平。
- 各方法都不复用上一次调用的中间结果（GEMMul8 的 `SKIP_SCALE`、我们的 prepared 都关）。复用另列一张表，两边都开。
- `FastFp64` 的保证更弱，不和上面的方法放在同一列比。

## 2. 什么叫同精度

> **2026-12-28 起改口径**，用户：「1 我和它15模大 然后 我 和fp64 原生精度 打。。。（这样公平啊」。分两场：对 GEMMul8 都用 15 模，并排列误差，不称同精度；对原生 FP64 和 cuBLAS 模拟用 `NativeLevel`，误差不比原生大。抽样加到 16384 个，1024 个的结果同时保留。见[记录](../experiments/2026-12-28_two_fights/summary.md)。下面的主口径比原生严，只用于 `NativeCompat` 的旧数据。

**主口径：满足我们承诺的界。** 对每个抽样元素（α = 1，β = 0）：

|Ĉ − AB| ≤ u·S + ½ulp(T)，u = 2⁻⁵³，S = |A||B|，T = AB 舍入一次

这就是 [默认契约](contracts.md) 的内容，对所有方法用同一把尺子，不需要另设容差。报告 `contract_ratio` = 左边除以右边的最大值，≤ 1 为满足。

**副口径：不比我们实际得到的误差差。** 即 M2、M3 表用的规则（[g4.py](../experiments/2026-12-22_m2_gates/g4.py)）。保留它是为了和旧数据衔接。

- 抽样 1024 个元素，参考值是 `__float128` 点积（[sample_error.cpp](../benchmarks/gemm/sample_error.cpp)）。**只证明样本**：不合格元素占 0.3% 以上时，漏检概率才低于 5%。我们的界另有证明，GEMMul8 和 cuBLAS 没有，表注里要写明。
- 每行同时报 `contract_ratio`、最大 e_elem（误差 / S）和最大 ULP。ULP 不作判据：正负抵消严重的元素，误差合格时 ULP 仍可能很大。我们自己 `normal` 8192 就有 5.11 ULP，cuBLAS 模拟是 1.33，要照实写。
- cuBLAS 模拟和原生也按主口径标「满足 / 不满足」，不满足不剔除。

### 换口径后结论会变

用 [M3 原始数据](../experiments/2026-12-22_m3_interpose/raw/) 重算。旧数据没有 `contract_ratio`，这里用 e_elem ≤ u 代替。它比主口径严，所以 GEMMul8 真正的最优只会一样快或更快。正数表示我们更快：

| 分布 | 2048 旧 → 新 | 4096 旧 → 新 | 8192 旧 → 新 |
|---|---|---|---|
| uniform | −20% → −20% | +1% → +1% | +5% → **−2%** |
| normal | −22% → −31% | −3% → −14% | −1% → −13% |
| phi=2 | −25% → −34% | −12% → −16% | −10% → −18% |
| phi=4 | −40% → −40% | −24% → −24% | +74% → **−16%** |

按主口径，除 `uniform` 4096 基本打平外，都是事后最优的 GEMMul8 更快。对外写性能时以主口径为准。

## 3. 怎么计时

| 项 | 规定 | 依据 |
|---|---|---|
| 范围 | 合成矩阵：输入输出都在显存，CUDA event 包住整次调用，含主机端 planner、扫描和证明。应用：墙钟，前后各同步一次 | [bench_contract.cu](../benchmarks/gemm/bench_contract.cu)、[df_scf.py](../benchmarks/application/df_scf.py) 现有做法 |
| 连续运行 | 调用之间不插空闲 | 8192 上每次前空闲 20 ms，模乘快 18%（[12-18 诊断](../experiments/2026-12-18_batched_diag_fulda/summary.md)） |
| 预热 | **2026-12-28 起不再每个进程预热 90 秒**：卡连续在跑、方法轮换时，4096 上有无预热相差不超过 1.2%。以下是原规定。每个方法 2 次。N ≥ 4096 时，进程开头另用 cuBLAS 模拟 8192 连续跑 90 秒；参考值在这之前算好 | 8192 连跑 10 分钟的数据：开头比稳态快 4–7%，约 90 秒后差 1% 以内（[soak_calls.csv](../experiments/2026-12-22_m2_gates/raw/soak_calls.csv)） |
| 次数 | 每个进程 20 次；原生 10 次，N ≥ 8192 时 3 次 | 原生的 p10–p90 几乎总在 1% 以内 |
| 进程 | 3 个独立进程，方法顺序每次轮换起点 | 同一设置在 12-22 的两轮之间相差最多 3.8%（GEMMul8）和 1.2%（cuBLAS），单个进程看不到 |
| 报告 | 3 个进程的数据合并，报 median / p10 / p90，另列每个进程的中位数 | A 册 E2 |

**快多少**：对手中位数 / 我们中位数 − 1。两边的 [p10, p90] 不重叠才说快或慢，重叠就写「未分出胜负」。不另设阈值。

有效 FP64 吞吐 = 2MNK / 时间（复数 8MNK / 时间），不和 INT8 TOPS 混报。

## 4. 测哪些

**合成矩阵**
- 方阵 2048、4096、8192、16384，分布 `uniform`、`normal`、`phi=2`、`phi=4`（[matrices.h](../benchmarks/common/matrices.h)，种子固定）。
- 放不下或算不完的点写明原因，不留空。

**真实矩阵**
- 误差：用 `capture`（§7）从任意应用里存矩阵，按 §2 核对。
- 时间：DF-MP2 的 864×864×2176（[dump_mp2.py](../experiments/2026-12-22_mid_size/dump_mp2.py)），用 [bench_loop.cu](../benchmarks/gemm/bench_loop.cu)。

**应用**
- 每个算例跑：原生、RESIDUUM、cuBLAS 模拟、GEMMul8 钩子 15 模和 20 模。
- cuBLAS 模拟用 `CUBLAS_EMULATE_DOUBLE_PRECISION=1`，`CUBLAS_EMULATION_STRATEGY` 取 `performant`（默认）和 `eager` 各跑一次，报快的。
- 原生基线取 cuTENSOR 和 CuPy 两种收缩方式中快的一个。
- 每个进程里跑两遍，取第二遍。各方法交替运行，不把一种方法连着跑完。
- 次数按已有波动定：

| 部分 | 已有波动（原生，第二遍，不同进程） | 进程数 |
|---|---|---|
| DF-MP2 | 10.87–10.88 秒（5 次） | 3 |
| SCF / DF-HF | 6.28–7.29 秒（8 次） | 10 |

SCF 波动约 1 秒，差别小于这个量时多半只能写「未分出胜负」。新算例先用原生跑 3 次看波动，再归入其中一档。

**应用算没算对**
- 报与原生的能量差、迭代次数，并列出原生自己的重复波动。
- 能量差超过程序自己的收敛阈值（`df_scf.py` 是 1e-10 Ha）、不收敛，才叫「结果变差」。GEMMul8 15 模在现有算例上差 2.6e-11 Ha，**不算**。
- 每次调用够不够准另看真实矩阵的 `contract_ratio`。两件事分开写：单次乘法超界，不等于应用结果错。原生 DGEMM 自己也常超出这个界（它的理论界宽约 K 倍），所以说某个方法「不准」时，要同时给出它比原生还差的次数，`check_saved` 会统计。
- RESIDUUM 另报：模数分布、修补元素数、退回原生的次数及原因、这些调用占的时间。小问题走原生和证明不了走原生分开数。

## 5. 失败和异常

| 情况 | 处理 |
|---|---|
| 退回原生 | 时间照算，不剔除，注明次数和原因 |
| 误差不满足 §2 | 照报时间和误差，标「不满足」，不进同精度比较 |
| 显存不足、超时、崩溃、不收敛 | 该点写失败原因，附报错原文。不换小一号的问题顶替 |
| 计时中出现别的 GPU 进程 | 该段作废，从预热重来（`quiet_gpu.h` 会重测，但不会重新预热 90 秒，见 §7） |
| 个别次数特别慢 | 保留。不删离群值，由 p10 / p90 反映 |
| 某个方法在某个算例上更快 | 照报，包括比我们快的 |
| 重测 | 新旧原始数据都留，写明为什么重测 |

## 6. 环境

| 项 | 固定值（gpu-host，2026-12-23 查得） |
|---|---|
| GPU / CPU | RTX 5090，功耗上限 575 W / Core Ultra 9 285K |
| 驱动 | 620.70.10。12-16 的数据在 615 上测，不能直接对比 |
| 编译 | nvcc 13.4.92，`-O3 -arch=sm_120` |
| cuBLAS（合成矩阵） | 13.8.0，必须设 `LD_LIBRARY_PATH=/usr/local/cuda-13.4/lib64` |
| cuBLAS（gpu4pyscf） | 13.8.1，`pyscf-env` 自带 |
| GEMMul8 | v3.5.8，`a94ac1c`，`BACKEND=cuda GPU_ARCH=120` |

- **以运行时 `cublasGetVersion` 打印的版本为准。** 12-18 编译用 13.8.0，运行时却加载了 13.11.0，版本因此标错。
- 13.8.0 的模拟比 13.11.0 快（`uniform` 8192：27.7 对 25.0 TFLOP/s），所以用它作主基线。论文定稿前用当时最新版补测一次，版本分开列。
- 每次运行记录：版本、驱动、命令、环境变量、代码的构建目录、开始和结束时间，以及每秒的频率、功耗、温度和 GPU 进程列表。
- 开跑前查 GPU 进程和会反复启动任务的父脚本，不动别人的任务。
- 预计超过 5 分钟的先交计划表（E3）。产物放 `experiments/<日期>_<主题>/`，重跑时跳过 CSV 里已有的行（E8）。

**cuBLAS 实际选了哪条路。** `cublas_api.h` 里没有直接查询选路的函数。可用的是 `cublasSetFixedPointEmulationMantissaBitCountPointer`：[cuBLASLt 手册](https://docs.nvidia.com/cuda/cublas/index.html) 说对应属性会写回实际保留的尾数位数，没走模拟时写 −1；cuBLAS 本体的同名接口没写语义，5090 上实测（2026-12-23，13.8.0）：模拟写回 86 这样的位数，原生什么都不写（表里是 `bits=not written`），不是 −1。所以写了位数就是走了模拟。

## 7. 程序

运行入口是 [run_protocol.sh](../benchmarks/run_protocol.sh)，在 gpu-host 的仓库根目录执行。每一步都能续跑，重复同一条命令即可。

| 步骤 | 做什么 | 程序 |
|---|---|---|
| `build BUILD` | 用 `BUILD/obj` 里的库目标文件链接下面的程序 | |
| `synthetic BUILD OUT [N…]` | 合成方阵，3 个进程，方法轮换，结束后出表 | [bench_protocol.cu](../benchmarks/gemm/bench_protocol.cu)、[bench_table.py](../tools/report/bench_table.py) |
| `complex BUILD OUT [N…]` | ZGEMM，做法同上，另测只用 4M 的我们自己，写进 `results_z.csv` 和 `table_z.md` | 同上，最后一个参数 `z` |
| `real BUILD OUT 矩阵文件` | 真实矩阵的时间和误差，GEMMul8 从 14 模查到 20 模 | [bench_loop.cu](../benchmarks/gemm/bench_loop.cu) |
| `capture BUILD OUT 名字 GB 间隔 命令…` | 把任意程序实际相乘的矩阵存下来（每隔几次存一次，总量不超过 GB），再逐个核对各方法是否满足 §2 | 拦截器、[check_saved.cu](../benchmarks/gemm/check_saved.cu) |
| `app BUILD OUT 名字 轮数 命令…` | 应用，各方法交替运行，结束后出表 | [app_table.py](../tools/report/app_table.py) |

- `results.csv` 每个方法一行，逐次时间都保留，失败也占一行。想重测某个点，删掉那一行再跑。最后一列 `type` 区分实数（d）和复数（z），2026-12-29 之前的文件没有这一列。被打断时写了一半的行会自动删掉重测。
- 应用另跑一次 `residuum-times`：每次调用等 GPU 做完并记分阶段时间（`RESIDUUM_INTERPOSE_TIMES=1`），用来算退回原生的调用占多少时间。它不参加速度比较。
- 应用跑的时候每秒查一次 GPU 进程，发现别人就整次重来。
- `real` 不预热 90 秒：单次不到 1 ms 的乘积是否也受降频影响，没有测过。
- 2026-12-23 在 181（2080 Ti）冒烟通过：续跑、轮换、被打断后重新预热并重测、出表。那里我们的库走原生，GEMMul8 只有 INT8，所以没有验证 5090 上的路径。
- 旧程序 `bench_gemmul8.cu`、`bench_contract.cu` 不动，留作复现旧表。

还缺：

- 显存峰值口径不一：我们和 GEMMul8 是工作区大小，cuBLAS 是调用后句柄仍占用的量（下限），应用是每秒采样的全卡用量。
