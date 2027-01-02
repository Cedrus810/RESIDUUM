# M1 Task 10 & Task 11 · SM120 单模 INT8 MMA GEMM 与 V0 端到端 GPU DGEMM · 2026-12-18

**平台：** `gpu-host` RTX 5090（SM120，驱动 620.70.10），CUDA 13.4.92，CUTLASS v4.9.0（`0383f97e16189dd5872503395e2f9be7dcf26c3f`）。

**原始日志：** [env.log](raw/env.log) · [build_task10.log](raw/build_task10.log) · [build_bench_modgemm.log](raw/build_bench_modgemm.log) · [build_task11.log](raw/build_task11.log) · [sass_audit.log](raw/sass_audit.log) · [test_modgemm.log](raw/test_modgemm.log) · [memcheck_modgemm.log](raw/memcheck_modgemm.log) · [test_v0.log](raw/test_v0.log) · [memcheck_v1.log](raw/memcheck_v1.log) · [bench_modgemm.log](raw/bench_modgemm.log)。

## 1. Task 10：`modgemm` / `modgemm_tn` / `modgemm_tn_batched`

**交付文件：** `src/kernels/sm120/int8_gemm/modgemm.{h,cu}`、`tests/gpu/test_modgemm.cu`、`benchmarks/gemm/bench_modgemm.cu`。

**正确性与 SASS（对最新零 spill `modgemm.cu` 全量复跑）：**
- 16 组 golden × 16 模数、512 组尾部形状、`ldr=m+5` + 4096B canary、5 种 tile 配置、极值同号跨 chunk（`K` 至 266,240）、故意放大 `chunk=2×safe_k` 触发 INT32 环绕负向测试：**PASS**。
- `modgemm_tn`（16 组尾部/多 chunk `K=195`）与 **`512³` 全量精确核对（`SingleChunk` + `MultiChunk`）**：**PASS**。
- **大尺寸 `fast_path` 稳态流水线核对（`2048³ / 4096³ / 8192³`）**：`modgemm_tn_batched` 在全部模数上各抽 256 坐标（含角点与 tile 边界）对照 CPU 精确 `int64` 点积 `mod p`，且 `modgemm_tn` 单模输出与 `modgemm_tn_batched` slice 0 全矩阵 `memcmp` 逐字节一致：**全部 PASS**。
- `compute-sanitizer --tool memcheck`（含 `65×65×65` 及 `modgemm_tn_batched` 的 `135³` 尾部与 `256³` 快路径）：**0 errors**。
- SASS：`modgemm_tn_128x128_kernel` 128 regs、**0 bytes spill**、`task10_satfinite_sass_ops=0`（`ZERO_SATFINITE`）。

**G1 同形公平对照（RTX 5090，INT8 TOPS，median / 20 reps，每次测速均带 CUTLASS `C mod p` 输出抽检 `output_verify=PASS`）：**

| 形状 | CUTLASS 单模 (`1:1`) | `modgemm_tn` 单模 (`1:1`) | **1:1 比例** | CUTLASS `GemmBatched` (`16:16`) | `modgemm_tn_batched` (`16:16`) | **16:16 比例** |
|---|---:|---:|---:|---:|---:|---:|
| `2048³` | 566.92 | 422.07 | 74.4% | 657.98 | 555.23 | **84.4%** |
| `4096³` | 687.08 | 574.08 | **83.6%** | 693.64 | 526.29 | 75.9% |
| `8192³` | 747.15 | 598.87 | **80.2%** | 639.37 | 538.77 | **84.3%** |

注：G1 80% 门禁在同形公平口径下，`1:1` 单模于 `4096³`（83.6%）与 `8192³`（80.2%）达标、`2048³`（74.4%）未达标；`16:16` 批处理于 `2048³`（84.4%）与 `8192³`（84.3%）达标、`4096³`（75.9%）未达标（16 批独立 512 MB 缓冲区下 L2 竞争高于单模）。早先将 16 模合并启动对比单模 CUTLASS 的 `88.9%` 口径不公平，已收回。

## 2. Task 11：V0 端到端 GPU DGEMM

**交付文件：** `src/kernels/sm120/crt_v0/crt_pack.{h,cu}`、`src/blas/gemm/dgemm_m1.{h,cu}`、`tests/gpu/test_v0.cu`、`benchmarks/gemm/bench_v0.cu`。

**正确性（E1(a) 与 CPU `gemm_ref` 逐位一致）：**
- V0 与 V1 均通过 16 组 golden、64 组尾部形状（`uniform + ldc padding` 与 `phi=4`）、subnormal 输出、near-overflow Inf 输出、`K=140000` 跨 chunk、非有限输入与 P 不足拒绝（C canary 逐字节不变），`memcheck` **0 errors**。
- 大尺寸 `512³–8192³` 精确二进有理核对（4096 点 `exact_gemm_bits`）及端到端实测见 [Task 12 实机报告](../2026-12-18_task12_fulda/summary.md)。
