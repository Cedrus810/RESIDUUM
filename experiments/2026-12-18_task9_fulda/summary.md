# M1 Task 9 · SM120 GPU `scan_matrix` + `encode_matrix` 实机验证 · 2026-12-18

**平台：** `gpu-host` RTX 5090（SM120），CUDA 13.4（`-std=c++20 -O3 -gencode=arch=compute_120a,code=sm_120a -ftz=false -prec-div=true -prec-sqrt=true -fmad=false -Xptxas=-v`）。

**交付文件：**
- `src/kernels/sm120/encode/encode.h`
- `src/kernels/sm120/encode/scan.cu`
- `src/kernels/sm120/encode/encode.cu`
- `tests/gpu/test_encode.cu`

## 资源与 SASS 核对

| Kernel | Registers | Spill (stores / loads) | Shared Memory | FP64 算术指令 |
|---|---:|---:|---:|---|
| `scan_stats_kernel<false>` | 32 | 0 / 0 | 128 B | 0 |
| `scan_stats_kernel<true>` (`q ≤ 64`) | 35 | 0 / 0 | 200 B | 0 |
| `scan_umax128_kernel` (`q > 64`) | 24 | 0 / 0 | 4096 B | 0 |
| `encode_kernel` | 38 | 0 / 0 | 0 B | 0 |

`cuobjdump -sass` 检索 `DFMA|DADD|DMUL|DSETP`：`ZERO_FP64_OPS`。

## 实机测试结果（E1(a) 逐字节一致）

| 测试项 | 结果 |
|---|---|
| Task 4 全部 16 组 golden 矩阵（A / B，`exp`、`exact`、`umax`、16 模 residue 平面，对照 `gemm_ref` `RefDebug`） | PASS |
| 形状扫描 `{1,2,31,32,33,255,256,257}² × {which=0,1}`（64 组 × 2） | PASS |
| `ld = rows + 3` padding 填 NaN（结果不变且 `flags == 0`）+ `1024×1024` 单点 `NaN / +Inf / -Inf`（`flags.bit0 == 1`） | PASS |
| Review Focus 1（`q=52` 进位 `|X|=2^q`）、5（全零行/列与 `-0.0`）、6（subnormal）、8（宽指数跨度）+ `q=80`（`s=24` 128-bit `umax`） | PASS |
| `2048×2048` `phi=4`（`which=0,1` 全量逐字节对照 CPU） | PASS（2.38 s） |
| `compute-sanitizer --tool memcheck`（全量测试） | PASS（`ERROR SUMMARY: 0 errors`） |

**原始日志：** [env.log](raw/env.log) · [build_task9.log](raw/build_task9.log) · [sass_audit.log](raw/sass_audit.log) · [test_encode.log](raw/test_encode.log) · [memcheck_encode.log](raw/memcheck_encode.log)。
