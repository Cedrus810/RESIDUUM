# M2 Task 16 & 17 · 通用形状与 α/β epilogue · 2026-12-21

2026-12-21。按计划进入 M2，本次只做不需要用户拍板的 B 册 Task 16 与 Task 17（U4 取 B 册默认：rounded product + native FP64 epilogue）。只做正确性，**没有测速**。

**平台：** `gpu-host` RTX 5090，驱动 620.70.10，nvcc 13.4.92（`/usr/local/cuda-13.4`），`-O3 -std=c++20 -arch=sm_120`，构建命令见 [build.sh](build.sh)。CPU 侧在 181 本机（`build/m2-cpu`，GCC + GMP/MPFR）。

## 1. 交付

| 文件 | 内容 |
|---|---|
| `src/blas/gemm/dgemm.{h,cu}` | `dgemm(stream, plan, transa, transb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc, diag, ws)`。参数检查按参考 DGEMM / xerbla 顺序，`DgemmDiag::bad_arg` 给出参数序号；`m==0‖n==0` 不触碰任何指针；`alpha==0‖k==0` 只处理 βC，不访问 A/B；其余走 scan → 认证 → encode → modgemm → CRT + epilogue。V0（`modgemm_tn_batched` + `crt_pack`）与 V1（`fused_v1`）都支持 |
| 转置吸收 | `op(A)=Aᵀ`：对存储的 k×m 矩阵做列归约 `scan_matrix(1,…)`、`encode_matrix(1,…)`，平面布局正好是 K-major `[(l·m+i)·k+h]`；`op(B)=Bᵀ`：对 n×k 存储做行归约、`encode_matrix_a_rowmajor`，得到 `[(l·n+j)·k+h]`。modgemm / CRT 内核不感知转置，未新增内核 |
| `src/arithmetic/rounding/epilogue.h` | host/device 共用的 epilogue 规格：mode 0 `D=T`，mode 1 `D=fl(αT)`，mode 2 `D=fma(α,T,fl(βC))`；device 用 `__dmul_rn/__fma_rn`，host 用 IEEE 乘法与 `std::fma` |
| `crt_pack`、`fused_v1` | 新增 `Epilogue` 参数（缺省 mode 0，原有调用不变），mode 为模板参数 |
| `src/blas/gemm/epilogue.cu` | `scale_c`：β=0 写 +0 不读 C；β=1 不写；其余 `C=fl(βC)` |
| `src/blas/gemm/layout.h` | 64 位偏移、带溢出检查的乘法与跨度计算（驱动的 workspace 字节数与 debug 构建的 alias 检查使用） |
| 测试 | `tests/gpu/{test_dgemm_shapes.cu, test_epilogue.cu, dgemm_test_util.h}`、`tests/common/layout_offsets.cpp`（core）、`tests/integer_oracle/test_epilogue_bound.cpp`（GMP） |

`dgemm_m1` 没有改动。

**期望值的来源与 GPU 路径无关：** host 显式构造 `op(A)`、`op(B)`，用 CPU `gemm_with_budget`（相同 qA/qB）得到 T 的位模式，再按锁定顺序用 host `std::fma` / 乘法得到 D。整个 C 缓冲区逐位比较，padding 也在比较范围内；NaN 只要求两边都是 NaN。

## 2. 结果

| 项 | 结果 | 日志 |
|---|---|---|
| Task 16：4 种 (ta,tb) × (M,N,K) ∈ {1,33,64,129}³ × {uniform, phi=4} | V0、V1 各 512/512 逐位一致 | [test_dgemm_shapes.log](raw/test_dgemm_shapes.log) |
| Task 16：lda/ldb/ldc ∈ {min, +1, +17}³ × 4 ops × 3 形状，A/B padding 填 NaN、C padding 填 canary | V0、V1 各 324 例逐位一致，padding 不变 | 同上 |
| Task 16：A、B、C 指针各偏移 8 字节 | V0、V1 各 12 例逐位一致 | 同上 |
| Task 16：m=0、n=0（全部指针为 null）；k=0 × β∈{0,1,−2.5} × 4 ops（A/B 为 null） | 通过；k=0、β=0 时 C=+0 | 同上 |
| Task 16：非法参数 | transa/transb/m/n/k/lda/ldb/ldc 分别返回 `InvalidValue`，`bad_arg` = 1/2/3/4/5/8/10/13；A/B/C 为 null 时分别为 7/9/12；debug 构建下 C 与 A 重叠时为 12；C 逐字节不变 | 同上 |
| Task 16：64 位索引（host，不分配显存） | `ld=2^31+8`、`j∈{3,46341}`、`m=n=46341` 的偏移与跨度和 `__int128` 一致；溢出时报告失败，不回绕 | [cpu_new_tests.log](raw/cpu_new_tests.log) |
| Task 17：10 组 (α,β)（覆盖表中 7 行，含 α=−0.0）× 4 形状（含尾部）× 4 ops | V0、V1 各 160 例逐位一致，`DgemmDiag::path` 符合预期 | [test_epilogue.log](raw/test_epilogue.log) |
| Task 17：β=0、旧 C 全为 NaN | 输出不含 NaN（α ∈ {1, −2.5, 0}） | 同上 |
| Task 17：α=±0、A/B 为 null | 成功；β=1 时 C 逐字节不变 | 同上 |
| Task 17：α/β 取 NaN、±Inf（含 Inf·0 行） | 与 host 按字面运算的结果一致 | 同上 |
| Task 17：失败不提交（输入含 NaN/−Inf，β ∈ {0.5, 0}；s=2 强制 q 时 `PlanRejected`） | C 逐字节不变 | 同上 |
| Task 17：扩展认证界 $\lvert D-(\alpha AB+\beta C)\rvert\le\lvert\alpha\rvert(\text{bound}+\tfrac12\mathrm{ulp}(T))+\tfrac12\mathrm{ulp}(\beta C)+\tfrac12\mathrm{ulp}(D)$ | 13 个生成器（Phi 取 φ=1 和 φ=4，共 14 组配置）× 4 形状（最大 128³）× 4 组 (α,β)，用 GMP 有理数逐元素核对：949,399 个元素 0 反例；1,537 个非有限输出（NearOverflow 上溢）跳过 | [cpu_new_tests.log](raw/cpu_new_tests.log) |
| 回归：`test_v0`（Task 11/12 golden、64 形状、边界、K=140000） | 全部通过（mode 0 行为不变） | [test_v0.log](raw/test_v0.log) |
| CPU 回归：`build/m2-cpu` ctest | 8/8 通过（原 6 项 + 新增 2 项） | [ctest_cpu.log](raw/ctest_cpu.log) |
| `compute-sanitizer memcheck`（两个测试的 `--memcheck` 子集：4 ops × V0/V1、padding、偏移、退化、非法参数、α=0 null） | 均为 0 errors | [memcheck_test_dgemm_shapes.log](raw/memcheck_test_dgemm_shapes.log) · [memcheck_test_epilogue.log](raw/memcheck_test_epilogue.log) |

## 3. SASS 与寄存器

- FP64 指令计数（[sass_fp64.log](raw/sass_fp64.log)）：`crt_pack` 与 `fused_v1` 的 mode 0 实例都是 **0** 条 DMUL/DFMA/DADD；mode 1 每个输出 1 条 DMUL，mode 2 每个输出 1 条 DMUL 加 1 条 DFMA。scan / encode / modgemm 都是 0 条。
- 寄存器与 spill（[build_ptxas.log](raw/build_ptxas.log)）：epilogue 三种 mode 下，`fused_v1` 各实例的寄存器数和 spill 都与 12-18 的旧构建相同；`crt_pack` 0 spill。
- **旧构建本来就有的 spill**（同一份 12-18 `build_abook.log` 可查，不是这次引入的）：`modgemm_tn_128x128_kernel<false>`（K 超过 safe_k 的多 chunk 路径）128 regs、344 B spill；`fused_v1` 在 N≥4 时有 8–480 B spill，s=16 实际用到的 N=5 为 160 B（多 chunk）/ 48 B（单 chunk）。12-18 文档写的「0 spill」只对单 chunk 的 V0 路径成立。

## 4. 未做 / 限制

- 没有测速。α=1、β=0 时代码与旧版相同（SASS 0 条 FP64 指令，寄存器和 spill 不变），但端到端时间没有重新测。`op(A)=Aᵀ` 走 `encode_matrix(1,…)`、`op(B)=Bᵀ` 走行归约 scan（按列主序跨 ld 读取），这两条路径的速度也没有测。
- 64 位索引的 host 测试只覆盖驱动层的偏移和字节数计算。内核里的偏移用代码检查核对过，都是 `int64_t` 运算（`scan/encode/modgemm/crt_pack/fused_v1`），没有分配 >2³¹ 元素的显存去实测。
- 认证只到 L4（CRT 唯一重构）。精度契约、自适应 `s`、`Scale2D`/`OutlierSplit` 属于 Task 18，口径 U1–U3 要先由用户确认。
