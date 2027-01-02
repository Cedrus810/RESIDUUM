# Track N 第一份剖面：拦截之外的时间是什么（2026-12-24，gpu-host RTX 5090）

起因：真正值得研究的是剩下的 7.38 秒。其中究竟有多少是尚未加速的 FP64 计算，目前还不知道。

16 H2O，def2-TZVPP，拦截器打开，`nsys -t cuda`，取第二遍（SCF 5.46 s + MP2 3.63 s = 9.09 s；录制没有拖慢程序）。`prof.sh`、`ana.py`、`ana2.py`；原始文件在 gpu-host 的 `raw/`（71 MB）。

| 内容 | SCF | MP2 | 合计 s | 占比 |
|---|---|---|---|---|
| **没拦到的原生 FP64 矩阵乘**（`cutlass_80_tensorop_d884gemm`） | 4.23 | 1.06 | **5.29** | **58%** |
| RESIDUUM 的内核 | 0.28 | 1.20 | 1.48 | 16% |
| 三中心积分（`int3c2e_kernel` 等） | 0.32 | 0.62 | 0.94 | 10% |
| GPU 空闲 | 0.18 | 0.47 | 0.65 | 7% |
| 其余（本征值、解压、三角求解、CuPy 逐元素运算等） | 0.45 | 0.28 | 0.73 | 8% |

- 没拦到的矩阵乘在 SCF 里主要是 84 + 84 次大乘法，每次 22–34 ms。对应 `gpu4pyscf/df/df_jk.py` 构造交换矩阵 K 的两行：`contract('Lij,jk->ikL')` 和 `contract('nikL,jkL->nij')`。`contract` 走 cuTENSOR；cuTENSOR 用自己的内核，不经过 `cublasDgemm`，所以拦截器看不见（[interpose](../../docs/interpose.md)「不拦」一栏）。两行摊平下标之后都是普通矩阵乘。
- 所以这个应用里剩下的 FP64 大头仍然是矩阵乘，不是新的算术类型。这部分变成零成本的话，9.09 s 的理论下限是 3.80 s（2.4 倍）；全部积分变成零成本只有 1.1 倍。
- 只有一个应用，不能代表别的科学计算。积分内核是受 FP64 算力限制还是受别的限制，没有测。

## 2. 拦截 cuTENSOR（同一天）

`src/interpose/cutensor/`：记住程序建的张量和收缩描述，`cutensorContract` 时把能摊平成一次或等步长批量矩阵乘的收缩交给现有后端，没有新内核。摊平（`flatten.h`）用 6 万个随机收缩对暴力求和核对；真实 cuTENSOR 调用用 `tests/interpose/tensor_client.py` 核对。

16 H2O，def2-TZVPP，三次运行，第二遍，秒：

| | native | 之前 | 现在 |
|---|---|---|---|
| SCF | 6.53 | 5.43 | **3.88**（3.88–3.89） |
| MP2 | 10.88 | 3.53 | **3.25**（3.24–3.25） |

能量不变（SCF 差 ≤ 3e-12 Ha，MP2 12 位小数一致）。native 和「之前」的数来自 [应用记录](../2026-12-24_apps/summary.md)。

- `nikL,njkL->nij`（交换矩阵）22.0 → 2.6 ms。
- `Lij,jk->ikL` 仍归 cuTENSOR（25.9 ms）。当成 944 个小乘法的批量要 27 ms，没有收益。当成一次大乘法是 17.3 ms，但输出要再换一次下标顺序，没有做。
- 工作区默认 512 MB，只管这条路。1 GB 时 gpu4pyscf 按剩余显存把张量切得更碎，SCF 变成 4.43 s；不设上限时程序显存不足退出。
- 证明不了、预计不划算的收缩还给 cuTENSOR，不走我们自己的原生回退。

## 3. DFT 的剖面（B3LYP，16 H2O，def2-TZVPP，能量 + 梯度，拦截器打开）

`dft.py`、`kernels.py`，占墙钟的比例：

| | 总时间 s | 积分内核 | 原生 FP64 矩阵乘 | RESIDUUM |
|---|---|---|---|---|
| 直接积分，SCF | 50.32 | **87%** | 7% | 3% |
| 直接积分，梯度 | 11.09 | **85%** | 8% | 3% |
| 密度拟合，SCF | 10.02 | 3% | 59% | 21% |
| 密度拟合，梯度 | 5.29 | **56%** | 24% | 11% |

- 积分内核是 `rys_k_*`、`md_j_*`、`rys_ejk_ip1_*`、`sum_ejk_int3c2e_ip1`。它们受什么限制见第 4 节。
- **密度拟合 DFT 上我们收益很小，梯度还变慢了**（各一次）：SCF 11.46 → 10.55 s，梯度 4.83 → 5.19 s。原因是格点上的矩阵乘（约 500×500×4096）元素跨度太大，每遍约 2200 次证明不了，先花 1.8 s 做证明，再退回原生。

## 4. 积分内核的硬件计数器（ncu，每个内核只有最长的一次调用）

`ncu.sh`（要 root，用户跑），`ncu_table.py`、`ncu_load.py`、`ncu_mix.py`；原始数据在 gpu-host 的 `raw/ncu/`。

| 内核 | ms | SM 活动时间，平均 | FP64 忙，占 SM 活动时间 | FP64 忙，占整块 GPU 时间 | FP64 占执行的指令 |
|---|---|---|---|---|---|
| `rys_k_0000` | 26.7 | 93.5% | 86.3% | 80.6% | 29.5% |
| `rys_k_1000` | 35.9 | 98.5% | 81.3% | 80.1% | 25.3% |
| `md_j_2_1` | 66.7 | 70.8% | 87.7% | 62.1% | 46.5% |
| `rys_k_kernel` | 32.0 | 16.8% | 78.9% | 13.2% | 15.1% |
| `rys_ejk_ip1_kernel` | 302.6 | 9.9% | 87.5% | 8.6% | 23.7% |
| `sum_ejk_int3c2e_ip1_kernel` | 797.4 | 8.3% | 88.0% | 7.3% | 23.2% |
| `md_j_1dm_kernel` | 46.6 | 5.4% | 74.4% | 4.0% | 8.6% |

- 有活干的 SM 都卡在 FP64。DRAM 占用 ≤ 0.12%，没有寄存器溢出。
- 四个通用内核里大部分 SM 在这次调用的多数时间没有活，整块 GPU 在等少数 SM。
- 只看了最长的调用，偏向负载不均的情况；整体比例要用 `ncu_survey.sh`（后半段梯度已跑完：`rys_ejk_ip1_kernel` 308 次 8001 ms、SM 活动 36.4%、有活 SM FP64 忙 86.1%；`sum_ejk_int3c2e_ip1_kernel` 10 次 3084 ms、SM 活动 8.1%、有活 SM FP64 忙 87.5%）。

## 5. 修复 DF-DFT 白做证明：进程全局 + 128 分桶熔断器（2026-12-24）

日志分析（`build_sk/abi`，`dft.py df 16 def2-tzvpp`，两遍合计）：
- 失败的 4444 次调用分散在 **307 个不同的 `(M, M, 4096)` 形状**（`M ∈ [217, 554]`，因为每个 4096 格点块筛出的非零 AO 数不同），且 `libgdft.so` 里存在短命 `cublasHandle_t`，所以按 handle + 精确形状计数只能拦住 440 次。
- 在 `src/interpose/cublas/interpose.cpp` 加入进程全局、维度按 128 分桶的熔断器（同一桶连续 3 次 `NOT_PROVABLE` 后按 8→16→32→64 指数退避直通 cuBLAS，任意一次证明成功即清零；可用 `RESIDUUM_INTERPOSE_CIRCUIT=0` 关闭；`REFUSE` 和 `SAVE` 模式下自动关闭）。
- 结果（`dft.py df 16 def2-tzvpp`，第二遍，能量 `-1223.3860164586` 与最大梯度 `0.00974432` 逐位一致；Task 24 回归全通过）：

| 版本 | SCF | 梯度 | `not provable` 次数 | `circuit breaker` 次数 | `emulated` 次数 |
|---|---|---|---|---|---|
| native | 12.73 s | 4.97 s | — | — | — |
| 改前（仅 handle 精确形状） | 10.54 s | 5.25 s | 4444 | 440 | 1088 |
| **改后（全局 + 128 分桶）** | **8.65 s** | **4.83 s** | **204**（−95.4%） | **5208** | **1048** |

SCF 比改前再快 **1.89 s**（对 native 快 32%；第 3 节那次 native 是 11.46 s，按它算是 25%），梯度从慢 5.6% 回到快于 native。

## 6. 第二类算术（非 GEMM FP64）侦察与 5090 微基准（2026-12-24）

- **二进制侦察**：`cuobjdump --list-ptx` / `--list-elf` 检查 `gpu4pyscf/lib/libgvhf_rys.so` 和 `libgvhf_md.so`，两者**均不含 PTX**，只含 `sm_80 / sm_90 / sm_120` 的 cubin。因此对预编译 wheel 无法走 `cuModuleLoad` 零代码 PTX 重写，若要做第二类算术需走源码/头文件库或编译期 pass。
- **RTX 5090 微基准**（`benchmarks/micro/fp64_simt_poc.cu`，262,144 线程，0 spill）：
  - 纯 FMA 循环（2048 步 × 4 链）：`native double` 2.518 ms（16 regs）｜`df64`（~48b）0.874 ms（**2.88×**，31 regs，`2.07e-13`）｜`df64_fast`（~47b）0.713 ms（**3.53×**，31 regs，`2.54e-13`）｜`tf64`（~71b）3.986 ms（**0.63×**，40 regs，`2.00e-15`）｜`fp32` 上限 0.051 ms（**49.6×**）。
  - Rys 风格三项递推 + 4×4 收缩：`native double` 0.849 ms（36 regs）｜`df64_fast`（~47b）0.158 ms（**5.38×**，39 regs，`3.99e-14`）｜`tf64`（~71b）0.824 ms（**1.03×**，63 regs，`1.35e-15`）。
- **硬件结论**：在 RTX 5090 上，完整 >53 bit 的 SIMT `tf64` 没有加速（0.63×–1.03×）；而 ~47–48 bit 的 `df64_fast` 仅多 3 个寄存器即可拿到 **3.5×–5.4×** 实测加速且相对误差达 `~4e-14`（~14 位有效数字）。

## 7. `include/residuum/df64.cuh` 头文件库与完整 ERI `(ps|ss)` 实测（2026-12-24）

- 头文件库：`include/residuum/df64.cuh`（纯 FP32 SIMT，含 `+ - * / fma sqrt rsqrt exp`，8 字节对齐，与 `double` 同寄存器宽度）；主机单测 `tests/common/test_df64.cpp`（已接入 CTest `unit;core`，10 万次随机测试全部 7 个运算误差 `≤ 2.1e-14`）。其中 `exp` 的误差除过 (1+|x|)：真实相对误差在 |x| ≤ 10 时 5.4e-14，|x| ≤ 40 时 2.6e-13，|x| ≤ 80 时 3.8e-11（2026-12-25 用 200 万个随机点核对）。
- 目标内核寄存器余量（`cuobjdump --dump-resource-usage`，SM120 cubin）：`rys_k_0000` 96–100、`rys_k_1000` 111–128、`md_j_2_1` 108、`rys_ejk_ip1_kernel` 148（均 0 stack，余量 100+ 寄存器）；`md_j_1dm_kernel` 226、`sum_ejk_int3c2e_ip1_kernel` 250。
- RTX 5090 实测（`benchmarks/micro/bench_df64_eri.cu`，131,072 线程，0 spill）：

| 基准 | `native double` | `residuum::df64` | 加速比 | 寄存器（double → df64） | 最大相对误差 |
|---|---|---|---|---|---|
| `div`（512 次） | 0.876 ms | 0.095 ms | **9.21×** | 29 → **22** | `4.23e-14` |
| `sqrt`（512 次） | 0.913 ms | 0.114 ms | **8.02×** | 22 → **19** | `2.96e-14` |
| `exp`（512 次） | 1.713 ms | 0.299 ms | **5.73×** | 18 → **18** | `1.68e-14` |
| 完整 ERI `(ps\|ss)`（16 收缩 + Boys $F_0/F_1$） | 0.726 ms | 0.233 ms | **3.12×** | 94 → **96**（+2） | `1.25e-09`* |

\* `k_eri_psss_df64` 仅在入口 16 次读入与出口 4 次写出使用 `DADD`（热循环 0 条 FP64 指令）；**更正（2026-12-25）**：最大相对误差不在原来写的 `1e-18` 附近。重算的最差点是 1.43e-9，积分值 −1.4e-10，比 `1e-12` 的截断大；它来自正负抵消，绝对误差约 2e-19。另外，`bench_df64_eri.cu:121` 注释说 T ≥ 16 的渐近式「> 52 bits」，实际 T ≈ 16 处误差 3.6e-13，约 41 位；现在的 J、K、梯度内核不用这一段。随后已把 `df64(double)` 改为纯位操作（0 条 FP64 算术指令，10 万次单测全项 `≤ 3.3e-14`）。

## 8. gpu4pyscf v1.8.1 `libgvhf_rys_df64.so` 接入编译（2026-12-24）

**这个库是坏的，见第 9 节；现在用的库看 [任务切分](../2026-12-25_balance/summary.md)。**

- 位置：gpu-host 本地盘 `/path/to/gpu4pyscf_df64`（`v1.8.1` `5b284c2`，其余 `.so` 与 `deps` 软链自 `pyscf-env`，不改动共享环境）。
- 改动：`gpu4pyscf/lib/gvhf-rys/df64_rys.cuh`（Boys $F_0/F_1$）、`rys_roots.cu`（`#ifdef RESIDUUM_USE_DF64` 下切 `df64` Clenshaw 递推与 Boys）、`rys_contract_jk_ip1.cu`（`rys_ejk_ip1_kernel` 最内层收缩循环切 `df64`）。
- 产物：`gpu4pyscf/lib/libgvhf_rys_base.so` 与 `gpu4pyscf/lib/libgvhf_rys_df64.so`（仅 `sm_120`，构建脚本 `build_rys.sh`）。
- SM120 资源与 SASS 对比：
  - `rys_ejk_ip1_kernel`：FP64 SASS 指令 **1048 → 443（−58%）**，144 → 165 寄存器，**0 stack**。
  - `rys_k_0000`：80–81 → **76–78** 寄存器，0 stack；`rys_k_1000`：94–104 → **96** 寄存器，0 stack。
- （已测，见第 9 节）单进程 A/B 脚本 `bench_ab.py` 已就绪（`PYTHONPATH=/path/to/gpu4pyscf_df64 python3 bench_ab.py 16 def2-tzvpp`），因 gpu-host 上 NFS 挂载的 `pyscf-env` 卡死在 `rpc_wait_bit_killable` 暂未跑完，等 NFS 恢复或本地盘环境就绪后直接运行。

## 9. 端到端结果，以及一个设备链接 bug（2026-12-24 夜）

B3LYP 直接积分，16 H2O，def2-TZVPP，RTX 5090，不开拦截器，张量收缩走 cupy。同一进程内按「基线、five、all、all、基线」的顺序测，预热一遍不计。脚本 `bench_ab_fixed.py`（由常驻进程执行，依赖它的 import），日志 `bench_ab_16_fixed.log`。

| 版本 | SCF s | 梯度 s | 合计 s | 能量差 Ha | 梯度最大差 Ha/Bohr |
|---|---|---|---|---|---|
| 基线（两次） | 48.25 / 48.25 | 10.60 / 10.56 | 58.8 | ≤ 4.5e-13 | ≤ 5.5e-13 |
| `five`：只有 5 个文件用 `df64` | 44.64 | 7.62 | 52.3 | < 1e-12 | 5.8e-13 |
| **`all`：全部文件用 `df64`（两次）** | **44.61 / 44.63** | **7.45 / 7.45** | **52.1** | 3.2e-12 | ≤ 1.5e-12 |

梯度 1.42 倍，SCF 1.08 倍，合计 1.13 倍；SCF 都是 12 轮。

**第一次测是错的**（`bench_ab_16_bad_constants.log`）：能量差 5.6e-3 Ha，SCF 15 轮。原因：

- `df64` 的系数写成函数内 `constexpr df64`，nvcc `-dc`（可重定位设备代码）把它们放进显存，成为 `函数名$序号` 的弱符号。同一序号在不同 `.cu` 里对应不同的系数，设备链接时按名字只留一份。
- `residuum_boys01_df64…$9` 本该是 0.1，读到 1.0；`$10` 本该是 1/3，读到 1/14。于是 3e-7 < T < 1e-4 的 `(ss|ss)`、`(ps|ss)` 全错。单个 `.cu` 的微基准碰不到。
- 修法：`df64.cuh`（`exp`）、`df64_rys.cuh`、`rys_roots.cu` 里改成 `const df64`，变成立即数。修后水二聚体 J/K 误差 7.9e-13，与基线相同。
- `libgvhf_rys_df64.so`（18:59）是坏的，不要用。当时改用 `libgvhf_rys_df64_all.so`（之后又有更快的，见 [STATUS](../../docs/STATUS.md)），构建脚本 `build_rys_df64.sh all`，每次全部重编（原 `build_rys.sh` 不跟踪头文件，也没有 `RESIDUUM_USE_DF64`）。
- gpu-host 上运行要加 `LD_LIBRARY_PATH=/path/to/gpu4pyscf_wheel/x/gpu4pyscf_cuda13x.libs`，否则软链的库找不到 `libgomp`。`pyscf-env` 所在的 NFS 不是卡死，是很慢，导入要 4–9 分钟。
