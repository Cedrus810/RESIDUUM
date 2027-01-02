# RESIDUUM

[English](README.md) | **中文** | [日本語](README.ja.md)

在消费级 NVIDIA GPU 上加速 FP64 计算，施工中。版本 0.0.0，接口未稳定。许可证 [MIT](LICENSE)。

## RTX 5090 性能实测

### 矩阵乘 · 误差不比原生大，速度是原生 FP64 的 12–24 倍

默认 `NativeLevel` 设置下（Top-32 Cauchy–Schwarz 抽样 + 单趟扫描），12 组测试的抽样误差全部不比原生 FP64 大，**DGEMM 是原生的 12–24 倍（`uniform`/`normal` 上 16.3–24.4 倍），比 cuBLAS 模拟快 42%–158%**（[数据](experiments/2027-01-01_dgemm_p2/summary.md)）。在 `uniform` 与 `normal` 上，相对 GEMMul8（15 模）在 **4096 上快 18.0%–18.2%、8192 上快 16.7%** 且 `[p10, p90]` 区间完全不重叠（2048 上快 0.5%–0.8%）。

ZGEMM 仍用更严的 `NATIVE_COMPAT` 契约（[图](docs/figures/gemm_proved.png)），对 cuBLAS 模拟，12 组测试中有 11 组更快，唯一较慢的是 N = 8192、φ = 4，吞吐量低 5.8%。

![RTX 5090 上 DGEMM 的有效 FP64 吞吐量：上排误差不比原生大，下排两边都用 15 个模数](docs/figures/gemm.png)

上排的数字是对原生 FP64 的倍数。空心点表示 16384 个抽样元素的最大误差超过原生 FP64：同为 15 模时，φ = 2 上只有 GEMMul8 超过，φ = 4 上两边都超过。上排由 RESIDUUM 根据输入自动选模数。

[数据](experiments/2027-01-01_dgemm_p2/summary.md) · [`NATIVE_COMPAT` 数据](experiments/2026-12-23_opt_protocol/summary.md) · [PDF](docs/figures/gemm.pdf) · [SVG](docs/figures/gemm.svg)

### FP32 SGEMM · 融合 6×INT8 加速 1.8–2.2 倍

![RTX 5090 上 FP32 SGEMM 融合 6×INT8 相对原生 FP32 与单次 TF32 的加速与误差对比](docs/figures/fp32_gemm.png)

融合 6×INT8 的 FP32 内核（D3）在大方阵（2048³–8192³）上达到**原生 FP32 的 1.78–2.15 倍**，中等宽度形状（如 16384×1024×1024，权重预打包）最高 **2.26 倍**；相对 FP64 的 RMS 误差为 5.4×10⁻⁷–1.1×10⁻⁶，比单次 TF32（2.7×10⁻⁴–3.1×10⁻⁴）**低 280–550 倍**。宽动态范围输入会自动退回原生 cuBLAS SGEMM。

[数据](experiments/2026-12-29_fp32_d3/summary.md) · [PDF](docs/figures/fp32_gemm.pdf) · [SVG](docs/figures/fp32_gemm.svg) · [绘图脚本](docs/figures/performance.py)

### STRATA FP32 尾项内核 · non-FFT 三级折叠 Hartley（`fold3`）

![RTX 5090 上 96³、128³、192³、256³ 网格的 STRATA FP32 尾项内核延迟与相对 FP64 RMS 误差](experiments/2026-12-28_hartley_fold/tail_kernels.png)

在二级折叠基础上引入 N/8 三级空间折叠与频率配对（`m ↔ H−m`）及 6-warp 负载均衡（`hartley_fold3.cuh`，C++17 / NVRTC 兼容，0 寄存器溢出），相对旧折叠版减少 2.2–2.45 倍 FMA。RTX 5090 实测：**96³ 仅 12.7 µs**（cuBLAS 的 2.78×、cuFFT 的 1.86×），**128³ 为 23.7 µs**（3.12× cuBLAS、1.53× cuFFT），**192³ 为 76.0 µs**（3.92× cuBLAS、1.39× cuFFT），**256³ 为 325.9 µs**（2.80× cuBLAS、0.96× cuFFT），且相对 FP64 的 RMS 误差（1.38×10⁻⁷–2.21×10⁻⁷）在所有方法中最低。

[数据](experiments/2026-12-28_hartley_fold/summary.md) · [PDF](experiments/2026-12-28_hartley_fold/tail_kernels.pdf) · [SVG](experiments/2026-12-28_hartley_fold/tail_kernels.svg) · [绘图脚本](experiments/2026-12-28_hartley_fold/figure.py)

### 直接积分 · 相同任务切分下，df64 加速 1.8–2.3 倍

![五个体系的 B3LYP 能量和梯度计算中，任务切分与 df64 算术各自带来的加速](docs/figures/df64.png)

左图只改变原生 FP64 的任务切分，右图固定切分后改用 `df64`。计时覆盖 gpu4pyscf 的 B3LYP 自洽场和梯度计算。五个体系的能量差均不超过 **1.8 × 10⁻¹¹ Ha**。16 水测两遍，其余各测一遍。

[分项对照数据](experiments/2026-12-25_balance/summary.md) · [PDF](docs/figures/df64.pdf) · [SVG](docs/figures/df64.svg) · [绘图脚本](docs/figures/performance.py)

## 两种加速方法

消费卡的原生 FP64 只有 FP32 的约 1/64。RESIDUUM 的方法是把 FP64 数换一种表示，让更快的单元来算：

- **余数表示，用 INT8 张量核**：缩放成整数，拆成一组互素模数的余数，逐个精确相乘，再用中国剩余定理还原，只舍入一次。用于矩阵乘，误差在计算前就能证明。
- **两个 float（`df64`），用 FP32 核**：高位和低位各一个 float，约 47–48 位。用于摊不成矩阵乘的计算，转换、加减、乘和乘加已有[离线绝对误差界](docs/df64_bounds.md)，完整积分内核仍靠原生 FP64 对照。

[项目定位与研究方向](docs/POSITIONING.md)说明为什么针对消费级 GPU，以及和 cuBLAS 模拟、GEMMul8 等已有工作的关系。方法、精度和应用案例见[项目总览](docs/OVERVIEW.md)。

## 现在能用什么

- **`dgemm`**（SM120，实测 RTX 5090）：NN / NT / TN / TT、任意 ld、α/β、退化形状。
- **`zgemm`**：复数乘法，N / T / C 任意组合，保证同样对实部、虚部成立。
- **误差可选证明**：默认按抽样估算，误差不比原生 DGEMM 大，不是证明。选 `NATIVE_COMPAT` 则保证量化误差不超过 2⁻⁵³·|A||B|。一种缩放证明不了时，依次试离群分离、逐元素修补和沿 K 切段（[ADR-0017](docs/adr/0017-scaled-panels.md)）；还是不行，或输入含 NaN/Inf 时，自动交给原生 cuBLAS。定义见 [contracts](docs/contracts.md)。
- **`df64` 头文件**：[df64.cuh](include/residuum/df64.cuh)，加、乘、FMA、除、平方根、倒数平方根、指数，全部用 FP32 指令。
- **内部 CPU 参考库**：定点量化、余数编码、精确 CRT，供 GPU 结果逐位核对。

## 矩阵乘性能明细

RTX 5090，`NATIVE_COMPAT` 契约，有效 FP64 TFLOP/s，括号内是对 cuBLAS 13.8.0 的 FP64 模拟：

| 数据分布 | 2048³ | 4096³ | 8192³ | 16384³ |
|---|---|---|---|---|
| uniform | 24.3（+121%） | 32.2（+73%） | 35.5（+30%） | 41.1* |
| normal | 20.6（+92%） | 27.4（+51%） | 31.2（+18%） | 未测 |
| phi=2（宽动态范围） | 18.0（+78%） | 25.0（+51%） | 26.6（+14%） | 28.0* |
| phi=4（更宽） | 13.3（+45%） | 19.3（+35%） | 24.2（+25%） | 未测 |

\* 16384³ 只和自己的旧版比过（[记录](experiments/2026-12-23_checklist/summary.md)），不按[基准协议](docs/bench_protocol.md)，没有同时测 cuBLAS 模拟。

`zgemm` 对 cuBLAS 模拟快 9%–143%，只有 8192³ `phi=4` 慢 6%。原生 FP64 是 1.5–1.7 TFLOP/s。测量方法和原始数据见[记录](experiments/2026-12-23_opt_protocol/summary.md)。

**速度上没有超过 GEMMul8**：12 个 `dgemm` 点里，2 个基本打平，10 个它用时少 9%–36%。这是和满足同一误差界的最快设置比，这个设置要知道误差之后才挑得出来；它的模数由调用者自己选，我们按数据自动选并给出证明。见[真实矩阵上的误差](experiments/2026-12-23_protocol/summary.md)。

## 应用案例

| 案例 | 用的方法 | 原生 | RESIDUUM |
|---|---|---|---|
| gpu4pyscf DF-MP2，16 个水分子 | 余数表示，拦截接入，程序不改 | 10.9 s | 3.3 s，能量 12 位小数一致 |
| LJ38 转移矩阵反复平方，4096 阶 | 余数表示 | 4.87 s | 2.57 s，误差小于 1e-12 |
| gpu4pyscf 四中心直接积分，五个体系的 B3LYP 能量 + 梯度 | `df64`，实验代码，不在库里 | 1 | 1.8–2.3 倍，能量差不超过 1.8e-11 Ha |

直接积分的倍数是在两边都做同样任务切分时量的。任务切分是单独的调度改进，原生内核同样受益，自己有 1.5–6.2 倍；两者合起来是 2.8–13.5 倍。明细见[项目总览](docs/OVERVIEW.md)。

## 从 C 调用

```c
#include <residuum/blas.h>
residuum_handle h;
residuum_create(&h, 0);
residuum_dgemm(h, RESIDUUM_OP_N, RESIDUUM_OP_N, m, n, k, &alpha, A, lda, B, ldb, &beta, C, ldc);
residuum_destroy(h);
```

A、B、C 是设备指针，列主序，异步返回。构建 `libresiduum.so`（需要 `third_party/cutlass`）：`cmake -S . -B build/lib -DRESIDUUM_ENABLE_CUDA=ON -DCMAKE_BUILD_TYPE=Release && cmake --build build/lib --target residuum`。

GPU 还要带桌面或别的程序时：`residuum_set_budget(h, RESIDUUM_BUDGET_BACKGROUND)`，每个内核短于约 16 ms，结果逐位不变，8192³ 慢 2%–5%。

小矩阵上原生更快（单个方阵 N < 约 350，批量 N < 约 192）。加载实测数据后会自动切换：`residuum_load_tuning(h, "tools/autotune/data/rtx5090.txt")`。

只加速 SM120。其他架构能编译、能调用，但整次交给原生 cuBLAS。

已经编译好的 cuBLAS 程序可以用 `LD_PRELOAD` 直接接入，不用改代码，见 [拦截器](docs/interpose.md)。

用 CBLAS 或 Fortran BLAS 的 CPU 程序也可以，见 [CPU 端接入](docs/host_blas.md)。含传输时间，RTX 5090 对 24 核 Core Ultra 9 285K：4096³ 137 → 27 ms，8192³ 1071 → 123 ms（`uniform`）。

## 本机复现

需要 CMake ≥ 3.26、Make、C11、C++20。测试附加 GMP、GMPXX 和 MPFR。Python 参考使用 NumPy。

```sh
cmake --preset cpu-181
cmake --build --preset cpu-181
ctest --preset cpu-181 -L unit
python3 -B -m unittest discover -s tests/integer_oracle
```

没有 GMP、MPFR 或 Python 时，仍可运行最小回归检查。

```sh
cmake -S . -B build/core -DRESIDUUM_ENABLE_ORACLE=OFF -DRESIDUUM_ENABLE_CUDA=OFF
cmake --build build/core
ctest --test-dir build/core -L core --output-on-failure
```

仅构建 CPU 参考库可用 `cmake -S . -B build/reference -DBUILD_TESTING=OFF` 和 `cmake --build build/reference`，不依赖 GMP、CUDA 或 Python。全流程检查用 `python3 -B tools/golden/run_g0.py`，会刷新本机预设构建缓存、重做测试并写入当日实验日志，另需本机 NVCC。

GPU 测试目前用实验目录里的脚本编译，见[代码入口](docs/CODEMAP.md)。

## 文档

- [契约与支持域](docs/contracts.md) · [LD_PRELOAD 拦截器](docs/interpose.md) · [进度与证据](docs/STATUS.md) · [代码入口](docs/CODEMAP.md)
- [设计稿 v0.2](RESIDUUM_design_v0.2.md) · [原始 RFC v0.1](RESIDUUM_design.md) · [分层施工与验收](docs/FOUNDATION.md) · [兼容边界与变更验证](docs/adr/0005-long-term-infrastructure.md)
- 施工计划 [A（M0–M1）](docs/plans/2026-12-16-residuum-construction-plan-A-m0-m1.md) · [B（M2–M6）](docs/plans/2026-12-16-residuum-construction-plan-B-m2-m6.md) · [C（多后端）](docs/plans/2026-12-16-residuum-construction-plan-C-fp64-backends.md)
- [CPU 入口](src/arithmetic/reference/gemm_ref.h) · [来源登记](docs/PROVENANCE.md)
