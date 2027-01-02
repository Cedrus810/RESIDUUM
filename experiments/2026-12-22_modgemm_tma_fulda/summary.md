# modgemm 升级：TMA + 256×128×128 · gpu-host RTX 5090 · 2026-12-22

2026-12-22。独占 GPU，驱动 620.70.10，nvcc 13.4.92，cuBLAS 13.8.0。构建见 [build.sh](build.sh)。ncu 仍无权限（`ERR_NVGPUCTRPERM`），以下靠对照实验和消融。

## 1. 端到端结果（有效 FP64 TFLOP/s，中位数，20 次）

| 分布 | N | cuBLAS 模拟 | 默认模式，升级前 | 默认模式，升级后 | 对模拟 |
|---|---|---|---|---|---|
| uniform | 2048 | 11.01 | 18.23 | **19.70** | +79% |
| uniform | 4096 | 18.77 | 24.24 | **28.68** | +53% |
| uniform | 8192 | 27.71 | 27.12 | **33.63** | +21% |
| normal | 2048 | 10.78 | 12.50 | **13.60** | +26% |
| normal | 4096 | 18.28 | 15.43 | 18.86 | 未分出胜负（区间重叠） |
| normal | 8192 | 26.76 | 17.57 | 21.43 | −20% |

`uniform` 最大误差 0.5 ULP，模拟 1.3–1.4 ULP。`phi=2/4` 默认模式仍退回原生。`FastFp64` 在 `normal` 8192 上是 31.48（s=17，误差 5.2e-18，模拟 9.5e-18）。完整数据：[bench_contract.log](raw/bench_contract.log)、[bench_v0.log](raw/bench_v0.log)。

## 2. 做了什么

- `src/kernels/sm120/int8_gemm/modgemm_tma.cuh`：TMA 取数，256×128×128 块，8 个 64×64 的 warp，两级 SMEM，寄存器双缓冲，余数先收进 SMEM 再按 16 字节整列写回。多 chunk 时原地约减，不占额外寄存器。0 spill。
- `modgemm_tn_batched` 在 M > 128、K 是 16 的倍数、输入 16 字节对齐时用它，否则用原 cp.async 内核（`modgemm_tn_batched_cpasync`）。
- 旧内核的 SMEM swizzle 用行号低 2 位，`ldmatrix` 一次读的 8 行里第 r 行和第 r+4 行落在同一组 bank，每块要读两次。改成 TMA 的标准 64 字节 swizzle 后每块一次。**V1（`fused_v1.cu`）有同样的问题，没有改。**

## 3. 设计空间（TOPS，真实编码数据，连续运行）

[sweep1.log](raw/sweep1.log)、[sweep2.log](raw/sweep2.log)，程序 [probe_modgemm.cu](../../benchmarks/gemm/probe_modgemm.cu)。各完整变体的输出都与原内核逐字节相同。

| 变体 | 8192 | 4096 | 2048 |
|---|---|---|---|
| 原内核 | 539 | 506 | 448 |
| 原结构（探针版） | 547 | 527 | 468 |
| ＋无冲突 swizzle | 568 | 545 | 478 |
| ＋64×64 warp、双缓冲 | 594 | 566 | 503 |
| ＋256×128 块 | 627 | 599 | 536 |
| ＋TMA | 637 | 602 | 503 |
| ＋合并写回 | 655 | 628 | 572 |
| ＋K=128、两级（采用） | **674** | **642** | **582** |
| CUTLASS 批处理，三种块中最好 | 未测 | 595 | 523 |
| 消融：首批之后不再从显存/L2 取数 | 854 | 805 | 700 |
| 消融：再去掉 `ldmatrix` | 904 | 847 | 726 |

- 多数变体功耗在 530–575 W，受功耗限制。消融说明剩余差距主要在全局取数。
- 12-18 记录的 CUTLASS 639 TOPS（8192）用的是随机数据，这里没有在 8192 上重测。
- `util` 列按 NVML 采样时钟算，时钟波动大，只作参考。

## 4. 正确性

| 项 | 结果 |
|---|---|
| [test_modgemm_tma](raw/test_modgemm_tma.log)：180 种形状 × 3 模对精确点积（块边界、K 尾部、ldr、未对齐输出、多 chunk） | 通过，canary 不变 |
| 同上：全部乘积为 +R² 的最坏增长，1–4 个 chunk | 通过 |
| 同上：4096³ × 4 模与 cp.async 内核 | 全矩阵相同 |
| 回归 `test_modgemm`、`test_v0`、`test_abook_m1`、`test_dgemm_shapes`、`test_epilogue`、`test_contract`、`test_fallback` | 全部通过 |
| memcheck：`test_modgemm_tma`、`test_contract`、`test_fallback` 子集 | 0 errors |

## 5. 现在的耗时分布（8192，`bench_v0`，ms）

scan 1.63、encode 2.85、modgemm 24.93、crt 2.95，合计 32.41。modgemm 占 77%，其余三步 7.4 ms。
