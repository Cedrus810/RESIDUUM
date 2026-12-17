# RESIDUUM 施工计划稿 v0.1 — C 册：多后端 FP64 加速

> **给施工方：** 本册只写规格，包括文件、接口签名、行为约定、必测用例和验收判据，不提供实现代码。总则沿用 A 册：必读清单、D 项、Global Constraints、E1–E10、L1–L10、验收方资产。B 册的 U1–U5 同样适用。
> **设计稿：** `RESIDUUM_design_v0.2.md`（本册的 RFC 引用以 v0.2 为准；A/B 册的 `§` 仍指 v0.1）。
> **依据：** [ADR-0006](../adr/0006-scope-fp64-acceleration-all-units.md)（范围）、[ADR-0007](../adr/0007-arithmetic-plan-ir.md)（算术计划 IR、类型规则、各单元岗位、已纠正的说法）。用户 2026-12-16 原话：「我们要做的 不只是 INT8  要做 就是要做 fp64 加速 玩意儿。。。 fp32等 都大量纳入。。。。 我们要做的是  因为 消费卡 fp64太慢 要给 fp64+++++++速度」

**Goal：** 在 SM120（RTX 5090）上「有啥用啥」：每种计算单元承担它净收益最高的那部分工作（ADR-0007 §2）。每个后端要有自己的数学 ADR、逐位可核对的 CPU 参考和认证误差界，最后由 planner 在已认证的后端里按实测成本挑最快的。

**和 A/B 册的关系：**

| 位置 | 变化 |
|---|---|
| A 册 Task 0–6 | 不变，已交付 |
| A 册 Task 7 | 原表照做；C0 补测其余单元。C0 不依赖 CUTLASS，因此**不受 D4 阻塞**，现在就可以开工 |
| A 册 Task 9–15 | 不变，作为 INT8 CRT 主线（`ModularInt8`）继续 |
| A 册 GC13 | 按 ADR-0006 第 3 条解释：FP32 多字和切片可以被选中，前提是已证明满足契约；Path C 仍是严格契约的最终回退 |
| B 册 Task 18 | `Scheme` 枚举扩展为下文后端登记表；planner 在全部已认证后端里选 |
| B 册 Task 20 | 并入本册 C5（切片族），原 Task 20 作废 |
| B 册 M6 | 新增 Track N（非 GEMM FP64），见本册末尾 |

---

## 后端登记表

「可达契约」一列只是上限，以各后端数学 ADR 的证明为准。目前每一行都还没实现、没实测。

| ID | 单元 | 数学 | 主要未知量（由 C0/C1 实测） | 可达契约（上限，待 ADR 证明） | 数学 ADR |
|---|---|---|---|---|---|
| `ModularInt8` | INT8 TC | Ozaki-II，RNS/CRT（L1–L10） | 无（A 册主线） | 全部（全 exact 行列时为精确乘积的一次 RNE） | 已有（A 册 L 系列） |
| `ModularNarrow` | FP8 / INT4 TC | 用窄格式能精确表示的整数做 residue，模数更小，s 更大 | 单元是否可用、吞吐、FP8 整数精确域 | 同上 | 0008 |
| `ModularImad` | INT32 CUDA core | RNS，模数约 2^k，用 32×32→64 宽乘累加，模数个数远少于 INT8 | `IMAD.WIDE` / `mul.hi` 吞吐，以及与 FP32 是否共享发射口 | 同上 | 0009 |
| `SliceInt8` | INT8 TC | Ozaki-I 定点切片 | 无 | 由切片截断误差界决定 | 0010 |
| `SliceF16` / `SliceBf16` / `SliceTf32` | FP16 / BF16 / TF32 TC，FP32 累加 | Ozaki-I 切片，片乘积和块内和都要能被 FP32 累加器精确表示 | **FP32 累加的吞吐**（GeForce 上 FP32 累加可能限速）以及 TC 累加的数值行为 | 同上 | 0010 |
| `SliceF32Simt` | FP32 CUDA core | Ozaki-I 切片，FMA 累加 | FP32 FMA 吞吐 | 同上 | 0010 |
| `MultiwordF32` | FP32 CUDA core | 多字浮点：FP32×2（约 48 位）、FP32×3（目标 ≥53 位），用无误差变换（TwoSum、FMA-TwoProd）实现 | FP32 FMA 吞吐、寄存器压力 | ×2：`FAST_FP64` / `BOUNDED` 的部分区间；×3：待证 | 0011 |
| `Hybrid` | 多单元同时 | 不再作为单独后端：任何混合都是一张 ArithmeticPlan 图，按 ADR-0007 §4 的规则组合 | C0 `concurrency` | 由 certifier 沿图合成 | 0007 |
| `OutlierSplit` | FP64 / FP32 CUDA core（稀疏部分） | ADR-0007 规则 6：离群元素整体剥离，稠密部分重新定尺度 | 离群值占比的真实分布 | 由稀疏部分的 δ 决定 | 0012 |
| `Scale2D` | 不占单元（属于分解方式） | ADR-0007 规则 4：尺度按（行 × K 块）取，在宽整数里移位合并 | K 块大小与额外移位成本 | 与所用乘积节点相同 | 0012 |
| `GradedTail` | FP16 累加 / FP8 / 块缩放 TC | ADR-0007 规则 5：低阶尾项用不精确的高吞吐单元计算，δ 记入界 | 这些单元的吞吐和误差行为（C0/C1） | 仅 `BOUNDED` / `FAST_FP64` | 0013 |
| `Native` | FP64 单元 | cuBLAS 原生（A 册 Task 8 的 `NativeBlas`） | 原生 FP64 吞吐（它是所有后端的比较基准） | 供应商语义 | — |

---

## 锁定定义（本册新增）

**M1 理论上限。** 后端 b 在单元 u 上的上限为 $\Theta_b = R_u / n_b$ effective FP64 TFLOP/s。$R_u$ 是 C0 实测的单元吞吐，换算成 GEMM 等价的 TFLOP/s，1 MAC = 2 ops。$n_b$ 是一次 FP64 乘加需要的单元操作数，各族的定义如下：
- Modular：$n_b = s$。s 是满足 L3/L4 的最小模数个数，K 固定时由生成器算出。
- Slice：每侧切 d 片，保留 $i+j\le d+1$ 的三角项，$n_b = d(d+1)/2$；d 由 ADR-0010 的片宽 β 和目标位数推出。
- Multiword、SliceF32Simt：$n_b$ = CPU 参考里每次 FP64 等价乘加的 FP32 指令数，从参考的操作序列直接数出来，是一个固定整数。
- CUDA core 上的切片（FP32 FMA 或整数 IMAD 当作精确整数 MAC）：累加器宽 $W$（FP32 为 24，IMAD 为 31，宽乘为 63），块长 $K_c$，片宽 $\beta=\lfloor(W-\log_2K_c)/2\rfloor$，片数 $d=\lceil q/\beta\rceil$，每次块末并入宽累加器花 $f$ 条指令，则 $n_b=\tfrac{d(d+1)}{2}(1+f/K_c)$ 乘以该指令相对 FP32 FMA 的发射成本。$K_c$ 取使 $n_b$ 最小的值，由 C2 逐项算出。

$\Theta_b$ 不含编码、累加、CRT、pack 的开销。任何文档都要标注「上限，不是实测」，沿用 GC20 的写法。

**M2 淘汰规则。** 在某个 K 区间上，如果 $\Theta_b \le R_{\rm FP64}$（C0 实测的原生 FP64 吞吐），后端 b 就退出该区间的 GEMM 赛道。理由：开销还没算，就已经不可能比原生快。淘汰要把数据和计算过程写进 C2 报告。这条规则只是算术推论，不是新设的阈值。

**M3 TC 精确域假设。** 浮点 TC 切片后端只在以下条件同时成立时才算精确：每个片乘积，以及从零开始的每个块内部分和，都是在累加器有效位数 $W$ 以内的整数（统一尺度之后）。$W$ 不取文档值，由 C1 探针实测下界给出。公开文献记录过 NVIDIA TC 累加的对齐截断和非 IEEE 舍入行为，施工方在 ADR-0010 里登记所查来源。超出这个精确域的方案不叫 exact（GC7）。

**M4 FP32 后端的逐位规格。** CUDA core 上的 FP32 后端（Multiword、SliceF32Simt、ModularImad）必须有一个**操作序列完全相同**的 CPU 参考（C++，`std::fma`，禁止 `-ffast-math`，禁止 FTZ/DAZ），GPU 输出与它逐位一致（E1(a)）。GPU 编译禁止 `--use_fast_math`，并显式写出 `-ftz=false -prec-div=true -prec-sqrt=true -fmad=false`；需要 FMA 的地方显式调用 `fmaf` 或 `__fmaf_rn`，不靠编译器收缩。浮点 TC 后端在 M3 精确域内同样要求逐位一致。

---

## Task C0：全单元 roofline 补测（只需要 D3，不需要 D4）

**文件：** `benchmarks/micro/{mma_f16_f32acc,mma_f16_f16acc,mma_bf16_f32acc,mma_tf32,mma_fp8,mma_int4,imad_wide,imad_hi,fp32_fma_dep,concurrency}.cu`，并入 A 册 Task 7 的 `run_micro.sh` 和同一个 `results.csv`。

**测什么：** 与 Task 7 用同一套方法（纯寄存器循环，E2）。每项一行 CSV，单位统一为 GEMM 等价 TOPS 或 TFLOP/s。

| 项 | 定义 |
|---|---|
| `mma_f16_f32acc` / `mma_f16_f16acc` | FP16 MMA，FP32 累加和 FP16 累加**分开测**（GeForce 上两者可能不同速） |
| `mma_bf16_f32acc`、`mma_tf32` | SM120 支持的 m16n8k* 形状里最大的那个，形状写进 CSV |
| `mma_fp8`、`mma_int4` | 先用 Task 6 式的已知答案探针确认可用，不可用写 `unavailable` |
| `imad_lo` / `imad_wide` / `imad_hi` | 32 位乘加（低 32 位）、32×32→64 宽乘（`mul.wide.u32` / `mad.wide`）、`mul.hi`。SIMT 切片走整数还是走 FP32，取决于这三项和 `fp32_fma` 的比值 |
| `fp32_fma_dep` | 依赖链 FMA（测延迟），和 Task 7 的吞吐型 `fp32_fma` 对照 |
| `concurrency` | 同一 kernel 里一半 warp 跑 TC MMA、一半跑 FP32 FMA，测两路各自吞吐，再与单独运行对比 |
| `fp64_plus_mma` | (i) 同一 kernel 里一部分 warp 跑 FP64 FMA、一部分跑 INT8 MMA；(ii) 两个 stream 上一个 FP64 受限 kernel 和一个 MMA kernel 并发。分别报告 FP64 吞吐比单独运行时下降多少、MMA 吞吐达到单独运行时的多少（ADR-0007 §7.3） |

**必测 / 交付：**
- [ ] 每项都有已知答案的正确性自检：MMA 用小整数矩阵；FP32 链与 CPU 逐位一致。自检失败的项不报吞吐。
- [ ] `results.csv` 每项给 median / p10 / p90，附 fingerprint。
- [ ] `concurrency` 报告两路同时运行时各自达到单独运行时的百分之多少，原样给出，不下结论。

**验收：** E2、E3（独占 GPU 的正式基准要先交计划表）。纯测量任务，没有通过阈值。

---

## Task C1：Tensor Core 数值行为探针（SM120）

**文件：** `tools/fingerprint/tc_numerics.cu`、`experiments/<日期>_tc_numerics_fulda/`。

**目的：** 给 M3 的累加器有效位数 $W$ 和各格式的精确域提供实测依据。

**探针（每种可用格式各做一遍：FP16 / BF16 / TF32 / FP8 的 FP32 累加，INT8 作为对照）：**
- [ ] 片乘积精确性：遍历格式内全部或分层抽样的整数值对，乘积与 CPU 整数乘法逐位比较。
- [ ] 累加对齐：构造一个大项 $2^{t}$ 加若干小项 $\pm1$，扫描 t，找出小项开始丢失的最小 t，得到 W 的实测下界。分别测「大项在前」和「大项在后」两种顺序，以及 k 方向内部和跨 MMA 指令两种累加。
- [ ] 舍入方式：构造恰好半个 ulp 的情形，记录结果是 RNE、截断还是其他。
- [ ] subnormal 输入和输出各自是否被 flush。
- [ ] FP16 累加：测有效位数、溢出和舍入行为，给 `GradedTail` 的 δ 模型提供依据。
- [ ] 块缩放 MMA（SM120 若支持 MXFP8/FP4 一类）：块尺度相同和不同两种情况下，累加是否精确，以及截断位数。

**交付：** 每种格式一张表（$W$ 下界、舍入方式、subnormal 行为、样本数），附原始输出。

**验收：** 这一步是给证明提供前提，所以必须如实报告。和文档值不符时以实测为准，并在报告里注明。

---

## Task C2：上限表与后端排序报告

**文件：** `tools/report/ceilings.py`、`experiments/<日期>_ceilings/report.md`。

**内容：**
- [ ] 按 M1 计算每个后端在 K ∈ {64, 256, 1024, 4096, 16384, 65536} 上的 $\Theta_b$。Modular 的 s 由 `generate_basis.py` 和 L3/L4 算出；Slice 的 d 采用 ADR-0010 的初稿。
- [ ] 按 M2 标出被淘汰的组合，写明计算过程。
- [ ] 按 $\Theta_b$ 降序排出剩余后端，同时列出各自可达契约的上限。
- [ ] 写明哪些数字依赖还没审过的 ADR 初稿。

**交付后：** 验收方据此给出各后端 C4–C6 的开工顺序，报给用户。`ModularInt8` 不参与排队，按 A 册继续。

---

## Task C3：各节点数学 ADR（0008–0013），验收方审过才写内核

每份 ADR 不超过两页，必须包含以下内容：
1. 编码：FP64 → 单元格式。输入是 L1 的解码结果，尺度沿用 L2 的行列尺度，或者给出替代方案并证明。
2. 精确域：每一步运算在什么条件下没有舍入。浮点 TC 引用 C1 的实测 W，INT32 给出位宽推导。
3. 截断误差和最终舍入的逐元素界，写成 L10 的形式，并且和 L10 的量化界分开列。
4. 对 B 册 U1–U3 三种契约各自能否认证，以及认证所需的统计量。
5. CPU 参考的操作序列（规格级描述，不是代码），供 M4 逐位对照。
6. 反例清单：哪些输入会让精确域失效，例如宽指数、大 K、subnormal、近上溢。

**必测（CPU，181，`ctest -L unit`）：** 每份 ADR 配一个 CPU 参考实现 `src/arithmetic/<backend>/`。对 A 册 Task 4 的全部生成器（≤64³）：
- [ ] 输出逐元素满足 ADR 第 3 条的界，用 GMP 有理数核对，零反例。
- [ ] ADR 第 6 条的反例输入要么被认证拒绝，要么仍满足界。
- [ ] 全 exact 输入时，和 `exact_gemm_bits` 的关系符合 ADR 的声明（相等，或在声明的界内）。

---

## Task C4–C6：各后端 GPU 内核

开工顺序由 C2 决定。每个后端走同样的三步，和 A 册 Task 9–12 同构：

| 步 | 交付 | 判据 |
|---|---|---|
| 编码 | GPU 编码 kernel 与 CPU 参考逐位一致 | E1(a) |
| 核心 | 单元 GEMM（片乘积、模乘积、多字内积） | E1(a)；G1：不低于同单元实测同形基线的 80%（基线是 CUTLASS 或 cuBLAS 的同格式 GEMM；SIMT 后端以 C0 的 FP32 FMA roofline 为参照） |
| 端到端 | 完整 DGEMM（M1 支持域：α=1，β=0，NN，列主序） | E1(a) 对照 CPU 参考；E1(b) 对照 $C^*$；同契约下对比 `Native`、`ModularInt8`、cuBLAS emulation、GEMMul8（E2） |

分组：C4 = Slice 族（INT8/FP16/BF16/TF32/FP32 SIMT 共用一套切片框架，按单元特化）；C5 = `MultiwordF32`；C6 = `ModularImad` 与 `ModularNarrow`。

**通用必测：** A 册 Review Focus 1–8 全部适用。另外加上：
- [ ] 各后端特有的精确域边界：块长恰好等于上限、超出上限 1。
- [ ] FP32 后端编译产物中没有 FTZ，也没有收缩出来的 FMA。检查 SASS 或 PTX。

---

## Task C7：异构计划（RIR）与 planner 接入

- 前置：C0 的 `concurrency` 结果，以及至少两种乘积节点已通过 C4–C6 端到端。
- 实现 ADR-0007 的 `ArithmeticPlan` 数据结构（可序列化，规则同 B 册 Task 18）和 certifier（规则 1–8，纯函数，CPU 单测）。
- 首批组合模板：(i) RNS 通道分到 INT8 TC 和 IMAD；(ii) `Scale2D` + `ModularInt8`；(iii) `OutlierSplit` + 任一稠密节点；(iv) 编码、CRT、epilogue 放到 CUDA core 上与 MMA 重叠。
- [ ] certifier 反例：违反规则 8（residue 和位置制部分和直接相加）、超出精确域却标为 exact、`NATIVE_COMPAT` 下用 `GradedTail`，三种计划都必须被拒绝。
- B 册 Task 18 的 planner：对每个候选后端调用 `capability` / `certify` / `estimate`，在已认证的后端里取 estimate 最小的。estimate 来自 autotune 数据文件（带 fingerprint）；没有数据时按登记表顺序取第一个已认证的。
- [ ] 同一输入换成不同后端时，输出都满足同一契约界，用 GMP 核对。
- [ ] 强制每个后端各跑一次，`get_plan_info` 报告的 scheme 与实际执行的一致。

---

## 按算术强度分工（替代按算子名分类）

消费卡原生 FP64 的屋脊点很低（FP64 峰值 / 显存带宽，由 C0 实测，粗估约每字节 1 flop）。

| 区间 | 算子 | 做法 |
|---|---|---|
| 低于屋脊（带宽受限） | AXPY、SCAL、GEMV、SYMV、TRSV，普通精度的 DOT/NRM2 | 原生 FP64 加访存融合，不做模拟 |
| 高精度契约下的规约 | 补偿、精确、可复现的 DOT/NRM2 | 每个元素十几到几十个 flop，变成算力受限：用 FP32 多字或整数长累加器 |
| 高于屋脊 | GEMM、SYRK/HERK、分块 TRSM、LU/Cholesky 的 trailing update、QR/特征值的分块阶段 | RIR 计划（主战场） |
| 待测 | FP64 FFT、逐元素超越函数和积分核 | 先做剖面（Track N），确认受算力限制后再定节点 |

## Track D：设备端 tile 原语（入口，不拆 Task）

依据 ADR-0007 §7：科学计算里 TC 是闲着的，用户自己的 kernel 应该能直接调用它。

| 入口交付 | 前置 |
|---|---|
| 接口草案 ADR：在用户 kernel 内调用的 tile 级 FP64 模拟乘法，需要说明 tile 形状、寄存器和 SMEM 预算、调用约定（warp 或 block 级）、精度契约如何声明 | C0 `fp64_plus_mma`、至少一种乘积节点通过 C4–C6 |
| 用户点名一个真实 FP64 kernel，标出其中的稠密小矩阵乘，估算换成 TC 原语后的收益 | D-N |

## Track N：非 GEMM 的 FP64 计算（入口，不拆 Task）

| 入口交付 | 前置 |
|---|---|
| 用户点名的 1–2 个真实 FP64 GPU 负载，各做一份 nsys/ncu 剖面：哪些 kernel 受 FP64 算力限制（不是带宽限制），以及它们占总时间的比例 | D-N（用户点名负载） |
| 对受算力限制的 kernel，评估 `MultiwordF32` 的逐元素原语（加、乘、FMA、除、sqrt、exp、log 等）：每个原语给出相对 MPFR 的 ULP 界和 C0 口径的上限 | 剖面结果 |

Level-1/2 BLAS 和带宽受限的 FP64 kernel 不在这里，原生已经够用（RFC §8）。

---

## 决策点（本册新增）

| 点 | 位置 | 用户决定什么 |
|---|---|---|
| C2 排序 | C2 交付后 | 是否认可后端开工顺序。验收方会给出建议，按数据排 |
| D-N | Track N | 点名哪些真实负载 |
| D-Hybrid | C7 前 | 如果 `concurrency` 显示 TC 和 CUDA core 不能真正并发，异构计划是否只保留「编码、CRT、epilogue 与 MMA 重叠」和「RNS 通道分单元」两种 |
