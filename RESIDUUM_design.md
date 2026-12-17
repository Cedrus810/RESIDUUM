# RESIDUUM — NVIDIA-native Emulated Precision BLAS

> **2026-12-16：本稿（v0.1）已被 [v0.2](RESIDUUM_design_v0.2.md) 取代。** 原文保留不动，供 A/B 册的 `§` 引用；章节对照见 v0.2 附录 A。

项目长期维护遵循[兼容边界与变更验证决策](docs/adr/0005-long-term-infrastructure.md)。 下方保留原始提案，首发平台已调整为 SM120，当前实现见[工程进度](docs/STATUS.md)。

> 独立项目技术设计 / Implementation RFC 0001  
> 版本：0.1 · 2026-12-16 · 状态：Proposed（未实现、未实测）  
> 首发：Linux / RTX 4090 (SM89)；第二平台 RTX 3090 (SM86)；后续 RTX 50 (SM120)。  
> 仓库建议名：`RESIDUUM`；全新仓库，非 Fork；建议 Apache-2.0（待确认）。

## 0. 项目定义

**不要把 Ozaki-II 移植到 NVIDIA；把高精度模拟算术重新组织成一套 NVIDIA 原生 BLAS。**

RESIDUUM 是面向低原生 FP64 吞吐 GPU 的设备端线性代数库。它将 RNS/CRT、定点切片、原生 FP64 与混合精度求解统一到一个具有明确数值契约的执行引擎。以 CuTe/warp-level MMA 为主要内核骨架，以消费者 GPU 的寄存器、GDDR 带宽和 SM 调度能力决定算法，而非以现有低精度 GEMM API 决定算法。

不是 Apple Metal 的移植，不是 GEMMul8 的 Fork，也不是 cuBLAS 的简单包装。可以调用 cuBLAS 作为基线及 fallback，但主力路径须有独立的 kernel 与调度器。

核心目标：

1. **NVIDIA-native**：融合 modular MMA 与精确 CRT，避免全局 INT32 中间矩阵；使模数维度成为内核调度维度。
2. **BLAS-native**：先交付真正可用的 DGEMM/ZGEMM，再向 SYRK/HERK、TRSM、batched、LU/Cholesky 扩展。
3. **Contract-first**：误差、舍入、溢出和 fallback 都是 API 的一部分；不把 FP64 存储格式等同于 FP64 数值准确度。
4. **Consumer-first**：显存预算、持续负载、PCIe、桌面响应与旧驱动兼容性优先；不依赖 HBM、TMA/TMEM 或 WGMMA。
5. **Algorithm-agnostic**：Ozaki-II 是第一个后端，不是整个库的数学边界。

### 0.1 非目标

首版不承诺替换全部 cuBLAS/LAPACK，不承诺所有矩阵都快于 cuBLAS，不承诺任意 GEMM 与任意供应商 FP64 实现逐位相同；不做多 GPU、Python 框架接入、量子化学集成作为 M1 前置条件。Persistent RNS 计算图、FP128 是后续研究，不阻塞产品主线。

## 1. 现状与差异化

截至 2026-12-16，CUDA 13.4 Update 2 已引入 Ozaki-II 与复数 2M，支持 Ampere 及更新 GPU；13.5 Update 1 release notes 还列出对 SYRK/HERK 等算子的 Ozaki-II 支持。cuBLAS 已具动态 mantissa 控制（ADP）、原生 fallback；GEMMul8 已是包含 BLAS-like 操作、INT8/FP8 后端的公开实现。不能把这些功能本身称作原创。

| 对手 | 必须比较什么 | RESIDUUM 的差异化假设 |
|---|---|---|
| cuBLAS native FP64 | 正确性、真实端到端时间 | 消费卡 INT8 计算资源再利用 |
| cuBLAS fixed-point emulation | 同契约、自动/固定精度、实际选路 | 专门针对 GeForce 的 tile/模数联合调优、可观察计划 |
| GEMMul8 | exact/fast、INT8/FP8、矩形、复数、BLAS-like | 自研融合 kernel、最少中间落地、缓存与 ABI |
| CUTLASS INT8 GEMM | 实测 MMA roofline | 衡量编码、约减和 CRT 的真正损失 |
| Metal-Ozaki-FP64 | 验证方法、准确度/性能分层 | 只借鉴规范，不迁移 Metal 代码或统一内存调度 |

竞争目标是验证上述差异化假设，而不是预先宣称已经领先。每个 milestone 都保留可否证的实验与降级路线。

### 1.1 不 Fork 的执行原则

- 从空目录建立独立 Git 历史、CMake、CUDA C++ 和 C ABI；不引入 macOS 构建、Metal shader、DYLD hook。
- 阅读原始 Ozaki 论文、GEMMul8 与 Metal-Ozaki 的契约，独立实现数学与测试生成器。
- 若实际复用 Apache-2.0 代码/文档，保留适用版权、LICENSE/NOTICE，标记修改，单独记录 provenance；其他项目也分别检查许可。不复制第三方实现作为新库的隐含依赖。
- 建议 `docs/PROVENANCE.md` 登记参考材料、是否复制、commit SHA、许可和修改路径。

## 2. 目标平台与硬件模型

| 架构 | 用途 | 主路径 | 注意事项 |
|---|---|---|---|
| SM89 / RTX 4090 | 首发、优化主机 | warp MMA INT8→INT32、cp.async | 24 GB GDDR6X，测量寄存器与 SMEM 约束 |
| SM86 / RTX 3090 | 兼容及回归 | 同一基本 MMA 骨架 | 24 GB；较旧驱动/工具链单独矩阵 |
| SM120 / RTX 50 | 第二阶段移植 | 探测支持的 warp MMA 和新格式 | 不假定与 SM100 指令一致 |
| SM80/90/100 | 对照或后续可选 | 各自架构插件 | 不为旗舰指令牺牲消费卡骨架 |

Ada SM 的公开约束包括 64K 个 32-bit registers / SM、最多 100 KiB shared memory / SM。实际 CTA 上限、SMEM carveout、寄存器分配粒度、时钟及整数流水线均由设备属性和实测决定。使用 dense INT8（不乘结构化稀疏的 2× 宣传系数）计算 roofline。GPU 计数以 1 MAC = 2 operations 计。

不把“INT8 一定快四倍”写成架构公理：FP16 累加格式、时钟、SKU、指令和实际 kernel 均会影响比值。M0 测出 INT8、INT4（可用时）、FP8（可用时）、FP32、FP64、`mul.hi`、多 limb 加法、寄存器/SMEM 吞吐及 GDDR 带宽。任何自动选择只依赖已验证 capability。

PCIe 独立显存原则：GPU 输入/输出留在设备；CPU 只生成静态计划或处理显式主机 API。Solver 的 panel 和 trailing update 优先均留在 GPU，CPU panel 只在性能实验中评估。不能将 Apple 统一内存无传输成本的假设搬过来。

## 3. 总体架构

```mermaid
flowchart TD
    A[CBLAS / CUDA C ABI / optional interposer] --> B[BLAS operation graph]
    B --> C[Contract + problem descriptor]
    C --> D[GPU exponent/range analysis]
    D --> E[Plan selector + calibrated cost model]
    E --> F[Modular CRT INT8]
    E --> G[Fixed-point slicing]
    E --> H[Native FP64 fallback]
    F --> I[Encode + MMA + reduce + CRT]
    G --> J[Slice MMA + compensated accumulation]
    H --> K[Native BLAS]
    I --> L[Certified epilogue / commit]
    J --> L
    K --> L
    L --> M[Device C + asynchronous diagnostics]
```

四层解耦：

- **Arithmetic**：整数化、RNS basis、精确重构、二进制舍入、误差分析。
- **Kernel**：具体 SM、MMA atom、layout、流水线、融合及 workspace。
- **Runtime**：计划、扫描、流、内存、缓存、fallback、autotuning。
- **BLAS / Solver**：标准算子语义与块分解、ABI、上层调用。

算术层 CPU oracle 与 GPU 实现共享规格，不共享为 GPU 特化的低层代码。`KernelPlan` 必须是可序列化数据，不让 dispatcher 依赖模板实例的内部布局。

## 4. 数学核心：定点化、RNS 与误差证明

### 4.1 Row/column scaling

对有限 binary64 输入，选择每行 A 和每列 B 的二进制指数 `a_i,b_j`，定义

$$
X_{ik}=\operatorname{RN}(2^{-a_i} A_{ik}),\qquad
Y_{kj}=\operatorname{RN}(2^{-b_j} B_{kj}),
$$

其中 RN 为整数 nearest-even rounding，不先用 FP64 乘法近似再取整。令 $\widetilde A_{ik}=2^{a_i}X_{ik}$、$\widetilde B_{kj}=2^{b_j}Y_{kj}$，则

$$
\widetilde C_{ij}=2^{a_i+b_j} Z_{ij},\qquad Z_{ij}=\sum_k X_{ik}Y_{kj}.
$$

整数化使用 binary64 sign/exponent/significand 解码及 shift/sticky；显式支持 subnormal 或在 M1 对其 fallback。禁止静默 flush-to-zero。

**扫描复杂度修正**：元数据大小是 $O(M+N)$，但首次完整扫描输入至少读取 $O(MK+KN)$ 个元素；只有缓存命中、预先提供元数据或应用可证明范围时才能省掉全扫描。采样只可选择候选计划，不能单独作为严格精度证明。

### 4.2 Moduli 选择与唯一重构

取两两互素正整数 $p_0,\ldots,p_{s-1}$，$P=\prod_l p_l$，将 X/Y 映射到居中 residue。为简单的 signed INT8 通道可取奇数模数 $p_l\le255$，允许更大的 signed residue 方案须独立证明表示范围。

$$
r_{l,ij}=\left(\sum_k (X_{ik}\bmod p_l)(Y_{kj}\bmod p_l)\right)\bmod p_l.
$$

用实际整数上界 $U_i=\max_k|X_{ik}|$、$V_j=\max_k|Y_{kj}|$ 得到 $|Z_{ij}|\le K U_i V_j$。严格唯一重构的充分条件为

$$
P>2\max_{ij} K U_i V_j.
$$

上界乘积也要使用宽整数或保守 log2 界，不允许其自身溢出。可进一步使用可证明的行/列 1/2-norm bound。模数表必须有 generator 与验证脚本，验证互素性、实际 P 位数、CRT 常数及每种 reduction 的正确域。`s=16` 是实验配置，不是固定 FP64 保证。

### 4.3 INT32 累加边界

居中 residue 若满足 $|r|\le R_l$，在每次归零的 MMA accumulator 内，安全块长为

$$
K_{\rm safe,l}\le\left\lfloor\frac{2^{31}-1}{R_l^2}\right\rfloor.
$$

若从非零 accumulator 开始，还须减去其最大绝对值。全 signed INT8 最坏 $R=128$，对应 131071 项；选择保守 65536 或更小并按 MMA K 对齐。每个 chunk 执行 exact modular reduction，再与 residue accumulator 合并。测试极值同号、负数、非整 tile、跨 chunk K。不能用 saturating MMA 掩盖 overflow。

### 4.4 量化、重构与输出舍入分别验证

令 $E_A=\widetilde A-A$、$E_B=\widetilde B-B$，则

$$
|\widetilde A\widetilde B-AB|\le |E_A||B|+|A||E_B|+|E_A||E_B|.
$$

对未溢出、nearest-even 的定点化，逐元素绝对误差可由半个量化步长界定。对输出 $\widehat C$，总误差包含：输入量化、模运算/CRT（exact path 应为零）、输出 RN 及 alpha/beta epilogue 误差。不得混为单一相对误差。

通用 GEMM：$D=\alpha AB+\beta C$。定义清楚采用哪一种 epilogue：`rounded product + native FP64 epilogue` 或 `wide exact dyadic epilogue + one RNE`。前者允许少量 FP64 指令，后者为更高成本研究路径。M1 仅 `alpha=1,beta=0` 的整数 CRT 到 binary64 无 FP64 算术可实现；不能推广为任意 alpha/beta 都免费无 FP64。

### 4.5 CRT 三种实现，按测量选择

**CRT-E：Exact incremental weighted CRT**（首选实验）：预生成 $w_l=(P/p_l)\,((P/p_l)^{-1}\bmod p_l)\bmod P$，累积 $S=\sum_l r_l w_l$（canonical $r_l\in[0,p_l)$）；最终 $S\bmod P$ 并居中。每个 channel 完成全部 K 后即可更新宽整数 accumulator，避免保存全部 residue plane。若使用非负权重直接求和，宽度至少覆盖 $P\sum_l(p_l-1)$；若做逐项模 P 约减则须证明 carry/中间乘积范围。

**CRT-G：Garner / mixed radix**：逐模数得到 mixed-radix digits，最终转换为宽整数。作为独立 oracle/实现；评估 O(s²) 依赖链和跨通道状态，不预设它比 CRT-E 快。

**CRT-F：固定点 mod-1**（后续）：只有在常数近似和所有 truncation 的合计误差足以证明精确恢复整数时启用。若用 nearest-rounded reciprocal 权重、无其他截断，一个常见充分条件为 $P\sum_l(p_l-1)<2^W$；任何不同实现须重新推导，包括 signed centering、近半区间与环绕边界。未满足时使用 CRT-E。禁止把近似结果误称 exact。

GPU 用 uint32 limbs + carry chain（`add.cc` / `addc` 等可评估），对照 uint16 limbs、`mul.hi` 和编译器 intrinsic。最终根据 sign、highest set bit、guard/round/sticky 直接 pack binary64 bits；测试 ties-to-even、subnormal、overflow、signed zero、进位跨 limb。CPU 参考用 GMP/MPFR 与整数实现交叉核对。

## 5. M1：SM89 fused INT8→CRT kernel 设计

### 5.1 三个独立基准，不盲追单 kernel

| Variant | 输入编码 | 模结果 | 目的 |
|---|---|---|---|
| V0 reference | 全局预编码 | 每模 GEMM 后独立 reduce/CRT | 最简单 GPU 正确性基线 |
| V1 fused output | 全局/分组预编码 | 同 CTA 按模 MMA 后直接宽整数累加 | 优先消灭全局 C_p |
| V2 full fusion | FP64 tile 按需加载和编码 | 同 V1 | 评估重编码与带宽交换 |

V1 应先于 V2：`cp.async` 负责搬运数据，不会免费完成 FP64→RNS 转换。V2 对每个 CTA 重复编码 A/B 的代价可能远高于一次全局编码，尤其存在许多 output tiles 时。应保留 V0/V1/V2，让实测决定默认策略。

### 5.2 候选 CTA 形状和资源估算

初始 atom（编译与微基准确认）：

```ptx
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32
```

从 `64×32×64`, 128 threads (4 warps), 2 stages 起步；并列测试 `32×32×64`、`64×64×64`、`128×64×64`。warp output mapping 由 CuTe TiledMMA 固定，尾部 predication 不允许 warp 部分 lane 跳过 MMA。

对 64×32 CTA，每线程平均 16 个 C 元素。若 P 约 128 bits，单元素 exact weighted CRT 加权和再预留约 12 bits，通常需要 5 个 uint32 limbs（精确数由 generator 给出），仅 CRT 状态约 80 regs/thread，另有 16 个 MMA accumulators、A/B fragment、地址、约减常数和临时 carry。不能直接假定 16 个模通道同时常驻寄存器（那会额外需要约 256 regs/thread 的 INT32 累加器）。

单模 INT8 shared A/B stage 下限：$(64+32)\times64=6144$ bytes；两阶段约 12 KiB，加 layout padding、同步及临时空间。若同一阶段同时缓存 4 模，约 48 KiB 起。V2 如果双缓冲 raw binary64 tile，另需最多约 96 KiB，必须采用更小 tile、混合缓冲或寄存器转换，不可直接叠加所有缓存。

| Tile M×N | 平均输出/线程 (128T) | 5-limb CRT regs/thread 下限 | 评估 |
|---|---:|---:|---|
| 32×32 | 8 | 40 | 高 occupancy 候选 |
| 64×32 | 16 | 80 | 初始主力 |
| 64×64 | 32 | 160 | 高寄存器压力 |
| 128×64 | 64 | 320 | 128T 下不可全寄存器保存；需要更多线程、分组或 SMEM |

例如 128 regs/thread ×128 threads = 16384 registers/CTA，忽略分配粒度时每 SM 最多 4 CTA；实际还受 SMEM、warp 上限等限制。M1 使用 `ptxas -v` 和 Nsight Compute 检查 registers/thread、local memory spill、eligible warps、shared bank conflicts。此表是设计估算，不是已测性能。

### 5.3 CTA 生命周期与循环顺序

```cpp
// Schematic only; not compilable CUDA.
for (Tile tile : persistent_grid_stride_tiles()) {
    WideAcc crt[owned_outputs] = {0};
    for (int p = 0; p < plan.num_moduli; ++p) {
        ResidueAcc res[owned_outputs] = {0};
        for (int kc = 0; kc < K; kc += safe_chunk[p]) {
            MmaAcc acc[owned_outputs] = {0};
            for (int kt = kc; kt < chunk_end; kt += BK) {
                async_load_encoded_tiles(p, tile, kt);
                wait_and_mma_int8(acc);
            }
            res = reduce_and_add_mod(res, acc, modulus[p]);
        }
        crt = wide_mul_add(crt, canonicalize(res), weight[p]);
    }
    for (auto e : owned_valid_outputs) {
        auto z = centered_exact_mod(crt[e], P);
        store_double_bits(e, pack_rne(z, row_exp[e.i] + col_exp[e.j]));
    }
}
```

核心顺序：**output tile → modulus → K chunks → MMA → exact CRT accumulation → final RNE**。不跨 CTA 做无证明的 carry/CRT。M1 禁止普通 split-K，因为定点尺度与 partial accumulation 需要额外的合并语义；M2 才比较 split-K partial residues、wide partials 或 exact modular reductions。

Persistent CTA 是候选，不是教条。静态 tile swizzle 为默认对照；动态任务队列只在不规则分组/尾部工作不均时开启。对大矩阵，persistent 调度不应牺牲 L2 中 A/B panel 复用；对桌面 GPU，限制工作波次和 kernel 粒度，避免长时间独占。

### 5.4 融合与数据布局

- Encoded A/B 使用 `basis × panel × packed tile` 为 V1 初始布局，比较 modulus-major 与 interleaved group layout；连续地址服务 coalesced load，CuTe swizzle 避免 SMEM bank conflict。
- 支持 `A/B` 不同 layout 与 `trans` 由 descriptor 决定，首版只实现一个物理布局，其他走 fallback。
- 可复用 `PreparedMatrix`：包含 device、dtype、logical layout、leading dimension、scale policy、basis ID、generation token、completion event。不能只按指针缓存，指针复用或内容修改会产生静默错误。
- 全局预编码内存约为 $s(MK+KN)$ bytes（INT8，忽略 padding）；8192 方阵 s=16 时约 2 GiB。V1 必须另测小 workspace 的 panel streaming。
- 全局 INT32 C_p 若全部写出，额外空间为 $4sMN$ bytes；8192 方阵 s=16 时 4 GiB。理想的一写一读流量至少 8 GiB。融合的收益取决于被消掉的真实流量，不能忽略新增 spill、输入重读和 CRT 成本。

### 5.5 内核系列扩展

候选策略：modulus 串行（最小状态）、modulus-group 并行（更高 MMA 供给但增加状态）、分组内 SMEM residue transpose、二维 CTA tile swizzle、panel reuse、输入指数扫描与编码融合。INT4、FP8 exact-integer mapping、pseudo-Mersenne reduction、Winograd modular GEMM 均作为独立 ablation；只有证明整数范围及实测净收益后合入主线。

## 6. Runtime：多策略、硬件感知与精度调度

```cpp
struct ProblemDesc {
    Op op; DType dtype; Layout layout;
    int64_t m, n, k, lda, ldb, ldc;
    Transpose ta, tb; ScalarDesc alpha, beta;
    DeviceId device; Stream stream;
};
struct Contract {
    AccuracyPolicy accuracy;
    double atol, rtol; bool deterministic;
    SpecialValuePolicy specials;
    size_t workspace_limit;
};
struct KernelPlan {
    SchemeId scheme; ArchId arch; BasisId basis;
    TileShape tile; int stages, modulus_group, safe_k_chunk;
    EncodePolicy encode; ReconstructPolicy crt;
    ErrorBound bound; size_t workspace;
};
```

`EmulationScheme` 接口：`capability(desc,contract)`、`estimate(desc,stats)`、`certify(plan,stats)`、`workspace(plan)`、`enqueue(plan,stream)`。算子和精度契约共同决定是否 eligible。

### 6.1 Path A/B/C/D

- **A Modular-CRT**：有限输入、足够 K、量化与范围证明成立；V0/V1/V2 可换。优先 INT8。
- **B Fixed-point Splitting**：Ozaki-I 或独立尾数切片；宽动态范围可能有优势，但需与 A 在实际输入上比较，不假设条件数能由指数跨度推断。需验证切片乘积的精确域及累加误差。
- **C Native FP64**：小问题、低算术强度、特殊值、无法证明误差、显存不足、未知架构的正式 fallback。调用关闭模拟的专用 cuBLAS handle 或明确原生配置。
- **D FP32×2 / 多字浮点（研究）**：两个 FP32 通常只能给出约 48 位有效尾数，不足以作为严格 binary64 fallback；范围和 subnormal 行为亦不同。仅用于独立误差契约或增加字数并证明的实现，绝不默认替代 C。

`phi` 指数跨度/分布只是一个特征。GEMM 的误差与元素范围、K、消去有关；矩阵条件数主要影响 solve 的误差放大。不要为了估计条件数而给每次 DGEMM 加 O(N³) 分解。

### 6.2 优化问题

$$
\min_{\text{plan}} T_{\rm scan}+T_{\rm encode}+T_{\rm MMA}+T_{\rm reduce}+T_{\rm CRT}+T_{\rm epi}+T_{\rm launch}+T_{\rm transfer}
$$

约束：`certified_error <= contract`, `unique_CRT`, `no_overflow`, `workspace <= budget`, `arch_supported`。估算各段重叠后，不重复计算已经隐藏的时间；实际用 end-to-end CUDA event 校准。初期 rule-based + microbench 参数，后期离线 autotuning 数据库，不急着训练神经调度器。

按 `(arch, op, layout, dtype, shape bin, exponent bin, contract, workspace, version)` 缓存计划，缓存不等于跳过本次输入证明。可选数据依赖选路使用 device flags + guarded kernels，或显式 preplan + prepared inputs。避免为读取 exponent stats 每次强制 `cudaDeviceSynchronize`；如果当前路径必须 host 决策，单独测量 D2H 同步成本并声明 graph capture 限制。Graph 路径优先固定 plan / GPU-side validation。

### 6.3 自适应模数数目

先用保守上界确定足够的 basis。后续研究每 tile 的 basis 分组与分级精度；所有 tiles 必须对各自的 bound 证明唯一重构。冗余模数可作为故障检测或概率校验，但不能仅凭“连续两个 basis 得到同一近似结果”承诺严格正确。

## 7. 数值契约：Contract as Code

把 accuracy 和 reproducibility 拆成正交字段，而不是互斥等级。

| Accuracy policy | 含义 | 行为 |
|---|---|---|
| `NATIVE_COMPAT`（默认） | 目标是预定义 FP64 forward error bound，不是逐位复制 cuBLAS | 证明成功用模拟，否则 native fallback；原生例外按供应商语义 |
| `BOUNDED` | 用户提供绝对/尺度化误差预算 | 只执行可证明满足预算的方案，否则报告无法满足；必要时高精度 fallback |
| `FAST_FP64` | 面向应用的可配置误差预算，初始 normalized tolerance 1e-14 | 显式 opt-in；不承诺接近零的普通 relative error |
| `CORRECT_ROUND`（研究） | 精确数学 GEMM/明确 epilogue 后单次 RNE | 需 exact superaccumulator 或认证等价算法；普通 FP64 fallback 不足以保证 |

`NATIVE_COMPAT` 可用 $\gamma_K=Ku/(1-Ku)$（$u=2^{-53}$，$Ku<1$）作为标准点积参考界的一部分，附带有限输入、无 overflow/underflow 或含下溢修正等假设。不是“IEEE-754 指定唯一 GEMM 实现”。alpha/beta 要单独合成误差预算。近零强消去下采用 $S=|A||B|$ 尺度化误差，若用户要求真正相对误差则需更严格证明或报告不能保证。

`deterministic=true`：相同版本、相同架构、固定 plan、相同输入和浮点环境下重复运行逐位一致。跨 GPU/驱动/版本一致另列认证目标；整数精确 CRT 并不能自动保证编码、特殊值和 epilogue 跨平台一致。

### 7.1 Verification metrics

设 $C^*=AB$ 为高精度精确参考（再按所定义的舍入取 binary64）。至少报告：

$$
e_{\rm elem}=\max_{S_{ij}>0}\frac{|\widehat C_{ij}-C^*_{ij}|}{S_{ij}},\qquad
e_{\rm norm}=\frac{\|\widehat C-C^*\|_F}{\|S\|_F},\quad S=|A||B|.
$$

同时报告 ULP median/p99/max、普通相对误差（仅非零）、绝对误差、zero-denominator count/absolute error、非有限值分类及 fallback 比例。alpha/beta 完整情形额外报告对应尺度 $|\alpha|S+|\beta||C|$。精确整数重构必须与 CPU integer oracle 一致；量化误差可非零，且必须与预算一致。

MPFR 不是设置 128 bits 就自动得到 exact truth：根据输入指数跨度和 K 选择足够精度，或用 GMP exact dyadic dot product 再一次 RNE；对关键 tie/极端指数用两种 oracle 验证。

### 7.2 测试矩阵

- 随机均匀 [-1,1)，HPL-like，宽指数 phi={0.5,1,2,3,4}（实现明确生成公式与 seed，对齐 GEMMul8 的具体版本），正态、稀疏重叠、行列尺度不均、强消去、rank deficient。
- 构造 exact ties、零分母、signed zero、min normal、subnormal、near overflow、NaN、Inf；单独处理 alpha/beta 的零值与特殊值语义。
- 方阵 128–16384（受显存约束），矩形、skinny K=16/32/64/128/256/512，非整 tile、large K overflow chunk、batch、stride、trans、leading dimension、unaligned、padding/canary。
- RNS：每模边界、负数 residue、正负 P/2 邻域、carry across limbs、随机大整数、P 不足时拒绝计划、额外模数故障注入。
- Runtime：workspace exhaustion、并发 streams、handle 生命周期、graph capture/replay、device scalars、fallback、不修改未使用的 C 三角区域、错误状态。

三层验证：Operator / Solver / Integration。任何正确性失败不得用平均误差或性能掩盖。CI 不必对所有 16K 矩阵做 MPFR 全量；小矩阵全量、较大矩阵固定 seed sampled dots + 独立 native baseline，并明确采样只验证样本而非全矩阵证明。

## 8. BLAS 不是 GEMM 的别名：算子路线

| 优先级 | 算子 | 实现思路 |
|---|---|---|
| P0 | DGEMM | 完整 layout/trans/alpha/beta、64-bit shape API、设备端 |
| P0 | strided/batched DGEMM | 小/中矩阵 dispatch、批量共享 plan 与元数据 |
| P1 | ZGEMM | 先 4M 基线；再独立验证 2M Gaussian modular 路径及尺度不对称 fallback |
| P1 | DSYRK / ZHERK | 只计算指定三角块；共享输入编码；Hermitian diagonal 语义 |
| P1 | DTRSM / ZTRSM | 块三角求解 + GEMM update；对角 solve 保证准确度，不把逆矩阵当默认 |
| P2 | SYMM/HEMM、SYR2K/HER2K | 利用对称结构，避免不必要 materialization |
| P2 | DOT/AXPY/NRM2/GEMV | native/专用 reduction 为默认；只有可证明有效的情形用模拟 |
| P3 | GETRF/POTRF/GETRS/POTRS | GPU-resident blocked solver + refinement |

Level-1/2 通常 bandwidth bound，不期待 Tensor Core 变魔术。先提供正确 native wrapper，待明确复用/融合场景再实现专用 RNS kernel。保留原生 BLAS 语义、column-major 及显式 row-major 适配，不搞只支持 contiguous square 的永久玩具库。

### 8.1 GPU-resident solver

LU：GPU panel pivot/search、行交换、TRSM、trailing update。Cholesky：GPU diagonal panel factorization + TRSM + SYRK。panel 使用 native FP64 或经过认证的更低精度；trailing updates 根据 shape 和契约选 RNS/切片/原生。用独立 stream 与 events 实验 lookahead，不把 panel 移到 CPU 默认路径。

混合精度 iterative refinement：保存原始 A/b；算近似因子，计算高精度残差 $r=b-Ax$，求校正 $d$，更新 $x\gets x+d$，按 backward error、停滞、iteration cap 决定升级精度或重分解。残差优先可信 native FP64 或更高精度认证路径，不能用与近似因子相同且未验证的误差掩盖失败。监测 normwise backward error

$$
\eta=\frac{\|b-A\hat x\|}{\|A\|\|\hat x\|+\|b\|}.
$$

评估 componentwise error、factorization residual、条件数、pivot growth、SPD/indefinite、1/16/64 RHS。病态系统小 residual 不意味着 forward accuracy。针对求解器不把 approximate factorization throughput 称作原生 FP64 FLOPS。

### 8.2 Persistent RNS（独立研究支线）

`RnsTensor` 携带 basis、scale、bound、error metadata。加法须同尺度或 exact 对齐，乘法尺度相加并更新范围；连续 GEMM 可省 CRT→再编码，但 rescaling、division、sqrt、pivoting 并非逐 residue 独立可做，需 base extension/宽整数重构及严格误差分析。先做小型 GEMM→AXPY→GEMM 图的 correctness demo，比较单独调用；不强行将任意 BLAS/LAPACK 全部 RNS 化。该支线不阻塞 M0–M4。

## 9. API、ABI 与运行时

### 9.1 设备端 public C API（草案）

```c
typedef struct residuum_context* residuum_handle;
typedef struct residuum_plan* residuum_plan_handle;
residuum_status residuum_create(residuum_handle* h, int device);
residuum_status residuum_set_stream(residuum_handle h, cudaStream_t s);
residuum_status residuum_set_contract(residuum_handle h,
                                     const residuum_contract* c);
residuum_status residuum_dgemm(residuum_handle h,
    residuum_op ta, residuum_op tb, int64_t m, int64_t n, int64_t k,
    const double* alpha, const double* A, int64_t lda,
    const double* B, int64_t ldb, const double* beta,
    double* C, int64_t ldc);
residuum_status residuum_get_plan_info(residuum_handle h,
                                      residuum_plan_info* info);
residuum_status residuum_destroy(residuum_handle h);
```

C ABI 使用 opaque handle、版本化 struct size、明确 pointer mode（host/device）、status/error 生命周期。默认 column-major GPU 指针，显式区分 host CBLAS API。`get_plan_info` 区分 enqueue-time plan 与 event 完成后的 diagnostics，不隐式全设备同步。未来 `prepare` / `execute_plan` / `release` 支持复用及 graph capture。

兼容语义：合法 m/n/k、leading dimension、transpose、alpha=0、beta=0、K=0、M/N=0、alias 规则。beta=0 不读旧 C（包括未初始化内存），并处理 `alpha==0` 时不访问 A/B 的约定；unsupported 特殊值情况按声明 fallback，不用乘零优化改变用户约定的行为。

### 9.2 LD_PRELOAD（M3，不是 M1）

Linux ELF 动态 interposition：显式 opt-in，先 `cublasDgemm_v2`，再其他已确认导出符号。通过 `dlsym(RTLD_NEXT, ...)` 获取真实符号，并用线程局部 reentrancy guard 避免递归；检查 symbol version、driver/toolkit、实际链接方式。静态链接、内部调用、某些 `dlsym`/cuBLASLt 路径不会自动拦截，必须文档化。

必须保留原 handle 的 stream、pointer mode、workspace/graph capture 约束、状态码和并发语义；不修改调用者 handle 的 math mode。未知状态直接透传。原生 fallback 用专用 handle（设备/stream 等状态一致），避免原 handle 正在启用模拟导致 baseline 或 fallback 不纯。

host `cblas_dgemm` / Fortran `dgemm_` 独立适配：主机指针不能直接假装 device pointer；只有传输与同步后的 end-to-end 明显有收益才调用 GPU；否则透传原 BLAS。LP64/ILP64 分开 ABI，不能混用。

fallback 只发生在未提交输出前；若 alpha/beta 非平凡且失败可能发生在部分写 C 后，须使用 staging + commit 或保存旧 C。GPU 异步执行错误不能在未获知错误时声称已自动恢复。错误后行为明确文档化。

### 9.3 显存及并发

- 每 device/stream/handle 资源独立或按 event 安全复用；使用可选 cudaMallocAsync pool，graph capture 期间选择预分配 workspace 或经过验证的 graph-compatible 路径。
- 用户 `workspace_limit` 是库工作区预算，不承诺限制整个进程显存。显存不足先缩小 panel/模数组，然后 fallback。
- `performance/balanced/background` 只调预算、CTA 调度与分块，不改变 accuracy。
- Background 模式可控制单次 kernel 的工作量、stream priority（提示而非严格 GPU 配额）、周期性让出，不承诺绝对桌面不卡。

## 10. 仓库目录与工程规范

```text
RESIDUUM/
├── CMakeLists.txt
├── CMakePresets.json
├── LICENSE                     # proposed Apache-2.0
├── NOTICE                      # if applicable
├── README.md
├── include/residuum/
│   ├── blas.h
│   ├── contract.h
│   ├── runtime.h
│   └── version.h
├── src/
│   ├── arithmetic/{quantize,rns,crt,rounding,bounds}/
│   ├── kernels/
│   │   ├── common/
│   │   ├── sm86/
│   │   ├── sm89/{int8_gemm,crt_fused,encode}/
│   │   ├── sm120/
│   │   ├── splitting/
│   │   └── native/
│   ├── dispatcher/{features,planner,cost_model}/
│   ├── runtime/{workspace,streams,prepared,diagnostics}/
│   ├── blas/{gemm,batched,rankk,trsm,level12}/
│   ├── solver/{lu,cholesky,refinement}/
│   └── interpose/{cublas,cblas,fortran}/
├── tools/{generate_basis,autotune,profile,report}/
├── tests/{integer_oracle,mpfr_oracle,contract_suite,abi,integration}/
├── benchmarks/{micro,gemm,solver,application,baselines}/
├── docs/{architecture,contracts,PROVENANCE,bench_protocol,adr}/
└── .github/workflows/
```

C++17/20 与 CUDA C++（按所选 CUTLASS 版本要求），C11 public headers，CMake + Ninja，Python 仅用于生成器/测试/分析。CUTLASS/CuTe 选择具体 commit 并锁定；不强依赖 PyTorch/JAX。首发开发兼容已有 CUDA 12.9 环境作为候选（先实际编译验证），独立 CUDA 13.4.2+/13.5 环境运行最新 cuBLAS 基线；必要时升级 NVIDIA driver 或用独立测试节点，不能假设老驱动兼容新 toolkit。CPU CI 无 GPU 也能跑数学 oracle；GPU CI 跑 SM89/SM86 与 Compute Sanitizer。SM120 无硬件时仅声明编译状态，不称运行支持。

## 11. Benchmark 与发布门禁

定义 real throughput $2MNK/t$、complex $8MNK/t$，时间用秒；报告 effective FP64 TFLOP/s，而不是 INT8 TOPS 混用。分别测 pure MMA、单模 GEMM、encode、CRT-only、完整 GPU pipeline、API e2e、host transfer e2e。报告 median/p10/p90、显存峰值、fallback rate、误差和实际执行计划。

设备 fingerprint JSON：GPU/SM、PCIe link、VRAM、driver、toolkit、cuBLAS version、CUTLASS commit、compiler flags、git SHA、clock/power/thermal、ECC（若可用）、输入 seed、basis、tile、workspace、timing method、warmup。Nsight Compute 记录 DRAM bytes、L2 hit、MMA utilization、eligible warps、stall、register spills；Nsight Systems 看 launch、synchronization 与 PCIe；10 分钟持续运行和能耗（NVML 支持时）另报。

理论参考：如果 dense INT8 实测为 $I_{8}$ TOPS，则每个 real product 需 s 次同形 modular GEMM 时，理想计算上限 $I_8/s$ effective TFLOP/s（不含编码/约减/CRT）。不把结构化稀疏峰值用在 dense 输入，也不把这个上限当作实测。

| Gate | 验收条件 |
|---|---|
| G0 arithmetic | 所有 exact CRT/rounding oracle 一致；越界拒绝、量化 error bound 成立 |
| G1 MMA | 单模 kernel 对照 CUTLASS INT8 / cuBLAS INT8；初始目标 ≥80% 实测同形基线，低于则记录原因 |
| G2 fusion | profiler 证明无全尺寸 C_p 写出、无显著 spill；V1 对 V0 在若干大 shape 有净收益 |
| G3 GEMM | 所有声明支持的 contract cases 通过；同精度对比 native、GEMMul8、cuBLAS emulation |
| G4 competitiveness | 探索目标：至少两个代表性大矩阵尺寸（如 4096、8192）对最强同精度基线有 ≥10% 稳定收益；失败允许保留可解释 niche 优势，不宣称全面领先 |
| G5 ABI | transpose/layout/scalars/stream/graph/fallback tests；不改原 handle；错误注入无静默损坏 |
| G6 solver | residual、backward error、failure escalation 正确；端到端优于至少一个匹配基线才宣称加速 |

阈值均是 proposed 工程门禁，不是目前已达成的指标。若无法超过 cuBLAS，定位可收缩到 prepared operands、低 workspace、bitwise deterministic 或特定 shape/精度组合，保留研究结果。

## 12. Implementation milestones（可直接拆成 issues）

### M0 — Foundation & adversarial baselines

- [ ] 新建独立仓库、LICENSE/NOTICE、ADR-0001（non-fork）、CMake、CPU/GPU 测试基础设施。
- [ ] 4090/3090 fingerprint；锁定 CUDA/CUTLASS；建立新版 cuBLAS 与 GEMMul8 可重复基线，记录实际模拟选路。
- [ ] Python/GMP/MPFR reference：binary64 dyadic decoding、scaling、RNS encode、CRT、RNE pack。
- [ ] Basis generator、安全 K、量化误差界、oracle golden vectors、phi/strong cancellation 生成器。
- [ ] roofline 与 NCU baseline，保存 CSV/JSON。

Exit：G0 通过、可复现性能/精度曲线，不需要先写完整 BLAS。

### M1 — SM89 single-kernel proof

- [ ] fixed plan `alpha=1,beta=0`，单一布局、方阵起步；s=16 候选，但先验证 basis 及量化预算。
- [ ] 单模 MMA + exact chunk reduce；V0 GPU reference。
- [ ] V1 tile-local CRT-E，uint32 wide accumulator + RNE pack；先 32×32/64×32 CTA。
- [ ] 对比 static/persistent CTA、1/2/4 modulus groups、CRT-E/G、SMEM/register variants；V2 原始输入 tile 编码作为实验。
- [ ] Nsight 检查 C_p global stores、spill、MMA utilization；运行同精度性能曲线。

Exit：G1/G2/G3 对 M1 支持域通过。若固定 CTA 融合 spill 严重，采用 smaller tile、modulus grouping 或 SMEM 中间态，不允许为“单 kernel”牺牲净性能。

### M2 — Production DGEMM & adaptive dispatcher

- [ ] general rectangular/trans/lda/ldb/ldc、alpha/beta、tail handling、batched。
- [ ] GPU stats、basis choice、formal bounds、Path B/C、memory-aware dispatch、prepared operands。
- [ ] 同一 API 对 SM86 回归；graph capture 的固定 plan；设备 scalar 支持或显式 fallback。
- [ ] 全契约 suite、稳定性、长期功耗测试；发布实验版 native C ABI。

Exit：G3/G4；不保证所有 shape 都加速，但所有声明支持的 shape 正确。

### M3 — Zero-code adoption

- [ ] LD_PRELOAD opt-in cuBLAS interposer、真实符号解析、递归保护、并发/stream/graph/error tests。
- [ ] optional CBLAS/Fortran host adapter，传输盈亏平衡；LP64/ILP64 独立测试。
- [ ] JSON diagnostics、runtime budgets、性能/正确性回归。

Exit：G5；实现透明回退，不以 GPU 拦截覆盖全部应用为承诺。

### M4 — BLAS-3 & complex

- [ ] ZGEMM 4M/2M、DSYRK/ZHERK、TRSM、batched、prepared operands；与最新 cuBLAS 同算子比较。
- [ ] SM120 port（实际硬件可用后验证）；INT4/FP8 mixed basis 作为受控 ablation。

Exit：每算子单独 G3/G4/G5；避免把 DGEMM 性能外推到全 BLAS。

### M5 — Device-resident LAPACK

- [ ] POTRF/POTRS 先做，GETRF/GETRS 后做；lookahead 与 FP64 residual refinement。
- [ ] 条件数、pivot growth、RHS 数量、病态 fallback；cuSOLVER/native 对照。

Exit：G6；同时输出 residual、factorization 精度和 end-to-end speed。

### M6 — Application & research branches

- [ ] PySCF/量子化学张量收缩、SCF 等重复 GEMM 作为 prepared operand 场景。
- [ ] xTB/SCC 或 Hessian 分解（按其实际 BLAS 调用比例选择）；不要将 sparse PB/MD 或所有算子假定为 dense GEMM 瓶颈。
- [ ] Persistent RNS algebra、tile-level adaptive modulus、FP8/mixed basis、exact rounding、FP128 研究。

## 13. 最有价值的四个独立研究问题

1. **Hardware-native CRT fusion**：模数不再是外部 GEMM 循环而是 MMA 内核的一等调度维度。用寄存器 live-range、carry 与共享内存模型决定顺序。验证 V0/V1/V2 性能与误差完全匹配。
2. **Amortized emulated BLAS**：prepared operands 和跨调用 scale/basis 元数据复用，回答“重复矩阵参与多次乘法时，真实盈亏平衡如何变化”。
3. **Certified precision planning**：以可证明 quantization/CRT/error bounds 约束架构特化 plan，分离准确度、确定性与吞吐；用最新 cuBLAS ADP 做强对照。
4. **Device-resident solver**：以 GeForce 的带宽/计算不均衡为约束，组合低精度 panel、认证 update 与高精度 refinement，避免 Apple 式 CPU/GPU 传输假设。

只有对现有文献和实现完成更完整的 prior-art review 后才确认论文 novelty。上述是研究假设与可量化的实验方向，不是已证实新算法。

## 14. 主要风险 / ADR

| 风险 | 决策 |
|---|---|
| 现有 cuBLAS/GEMMul8 已很快 | 最新版本同精度竞争；不以 native-only 加速比作为主要创新 |
| 融合 CRT 导致 register spill | 先 V1，小 tile、串行模数、宽整数 streaming；以 NCU 定夺 |
| V2 重复编码抵消带宽优势 | 保留 V1/PreparedMatrix，按 shape 及复用次数选择 |
| P 不足或 INT32 溢出 | 运行前认证、分 K chunk；失败加 basis 或 fallback |
| 误差接近零时相对指标失真 | normalized metrics + absolute/ULP，明确契约 |
| alpha/beta 精确实现太贵 | M1 限制；生产版 native epilogue 优先，exact dyadic 为研究 |
| GPU/host ABI 破坏 | M3 后置、显式启用、状态隔离、未支持直接透传 |
| 工具链和 driver 不匹配 | 分环境测试、锁定依赖，不静默用旧版本做所谓最新基线 |
| 项目范围爆炸 | DGEMM + correctness + 4090 融合净收益为第一产品；其他阶段不抢 M1 |

## 15. 参考资料（设计输入，不代表已复现）

- Ozaki, Uchino, Imamura, *Ozaki Scheme II: A GEMM-oriented emulation of floating-point matrix multiplication using an integer modular technique*, https://arxiv.org/abs/2504.08009 ; DOI https://doi.org/10.1177/10943420261467787
- RIKEN-RCCS, GEMMul8, https://github.com/RIKEN-RCCS/GEMMul8
- Metal-Ozaki-FP64, https://github.com/Heavy-YYMonster/Metal-Ozaki-FP64 ; 验证契约 https://github.com/Heavy-YYMonster/Metal-Ozaki-FP64/blob/main/docs/evaluation_contract.md （本次读取 SHA `42d221079d2de4ca404993c8797625a2da1c5603`）
- NVIDIA cuBLAS 13.4.2, https://docs.nvidia.com/cuda/archive/13.4.2/cublas/index.html ; 当前文档 https://docs.nvidia.com/cuda/cublas/
- NVIDIA CUDA Toolkit release notes（Ozaki-II 与 SYRK/HERK 更新）, https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/
- NVIDIA, Faster Scientific Simulations with New FP64 Algorithms in NVIDIA cuBLAS, https://developer.nvidia.com/blog/faster-scientific-simulations-with-new-fp64-algorithms-in-nvidia-cublas/
- NVIDIA PTX ISA, https://docs.nvidia.com/cuda/parallel-thread-execution/ ; Ada tuning guide, https://docs.nvidia.com/cuda/ada-tuning-guide/
- NVIDIA CUTLASS GEMM API, https://docs.nvidia.com/cutlass/4.8.0/media/docs/cpp/gemm_api_3x.html ; functionality, https://docs.nvidia.com/cutlass/latest/media/docs/cpp/functionality.html

---

**执行原则：先让数学可证，再让 kernel 像 NVIDIA，最后让接口像 BLAS。**

目前交付的是设计文档：未创建远程仓库、未编写可运行 CUDA 内核、未实际运行 benchmark。M0–M6 的门禁、首发 GPU、库名与许可证是本 RFC 的建议，不是用户已经确认的发布承诺。
