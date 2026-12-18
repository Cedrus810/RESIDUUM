# RESIDUUM — 消费级 NVIDIA GPU 的 FP64 加速库

> Implementation RFC 0001 · **v0.2** · 2026-12-16 · 状态：Proposed（大部分未实现、未实测）
> 取代 v0.1（`RESIDUUM_design.md`，保留原文供 A/B 册的 `§` 引用）。章节对照见附录 A。
> 首发平台：fulda RTX 5090（SM120）。SM89 / SM86 在有硬件前只声明编译状态。
> 决策记录：ADR-0001（独立实现）、0002（首发 SM120）、0005（长期维护）、0006（范围）、0007（算术计划 IR）。
> 当前进度只看 `docs/STATUS.md`。本文不记录进度。

---

## 0. 项目定义

### 0.1 一句话

**消费卡原生 FP64 太慢。RESIDUUM 把卡上所有计算单元（各精度 Tensor Core、FP32 / INT32 CUDA core、原生 FP64）都用起来，在明确的数值契约下给 FP64 计算提速。**

用户原话（2026-12-16）：

> 「我们要做的 不只是 INT8  要做 就是要做 fp64 加速 玩意儿。。。 fp32等 都大量纳入。。。。 我们要做的是  因为 消费卡 fp64太慢 要给 fp64+++++++速度」
> 「就是  本身消费级gpu  我们只能有啥用啥 你理解吧。。。」
> 「但是 你要考虑 科学计算 时候 tensor core 的确就是在吃灰。。。」
> 「简单说压榨 没一点算力 同意吧」

### 0.2 原则

1. **有啥用啥，按净收益分岗位。** 每种单元做它在这张卡上单位成本最低的那部分工作。峰值不相加：共享同一资源（发射槽、同一组 TC、寄存器、带宽）的单元不能被重复计算。每加入一个单元，都要用实测证明端到端时间变短。
2. **契约优先。** 误差、舍入、溢出、回退都是 API 的一部分。每条计算路径只能在它可证明满足的契约下被选中。FP64 存储格式不等于 FP64 精度。
3. **数学不绑定单一算法。** Ozaki-II（RNS/CRT）、Ozaki-I（切片）、多字浮点、原生 FP64 都是算术节点，由算术计划 IR 组合、由 certifier 认证、由实测代价模型选择（§5）。
4. **应用级目标。** 科学计算里 TC 本来闲着，占用它没有机会成本。优化目标是应用端到端时间，不是单个 GEMM 的时间（§5.5）。
5. **先让数学可证，再让 kernel 像 NVIDIA，最后让接口像 BLAS。**

### 0.3 非目标

首版不承诺替换全部 cuBLAS / LAPACK，不承诺所有形状都快于原生，不承诺与任意供应商 FP64 实现逐位相同。不做多 GPU，不把 Python 框架接入或量子化学集成作为 M1 前置条件。不为了用 TC 把所有算子强行改写成 GEMM（§9）。

---

## 1. 现状与差异化

截至 2026-12-16：

- CUDA 13.4 Update 2 引入了 Ozaki-II 与复数 2M；13.5 Update 1 列出了 SYRK/HERK 等算子的 Ozaki-II 支持。
- cuBLAS 有 ADP 和原生回退。cuBLAS 的 BF16x9（FP32 模拟）面向 compute capability 10.0 / 10.3 的数据中心卡。
- GEMMul8 是公开的 INT8 / FP8 实现。

这些功能本身都不能当成本项目的原创。

| 对手 | 必须比较什么 | RESIDUUM 的差异化假设 |
|---|---|---|
| cuBLAS 原生 FP64 | 正确性、端到端时间 | 消费卡上所有单元的再利用 |
| cuBLAS 定点模拟 | 同契约、实际选路 | 针对 GeForce 的多单元计划、可观察的计划、设备端原语 |
| GEMMul8 | exact / fast、INT8 / FP8、矩形、复数 | 融合 kernel、最少中间落地、异构计划 |
| CUTLASS 各格式 GEMM | 实测 MMA roofline | 编码、约减、重构的真实损失 |
| Metal-Ozaki-FP64 | 验证方法 | 只借鉴规范，不迁移代码 |

上述差异化假设都要靠实验验证，不预先宣称领先。独立实现原则见 ADR-0001。若复用第三方代码，在 `docs/PROVENANCE.md` 登记。

---

## 2. 硬件模型

### 2.1 平台

| 架构 | 用途 | 状态 |
|---|---|---|
| SM120 / RTX 5090（fulda） | 首发、优化主机 | 已实测：170 SM，32607 MiB（`nvidia-smi`；`cudaGetDeviceProperties` 为 32202 MiB），驱动 615.71.09，CUDA 13.4.2（`fingerprint.json` 记录 cuBLAS 13.8.0）；INT8 `m16n8k32` 已知答案探针 384/384 通过，memcheck 0 错误 |
| SM89 / SM86 | 兼容回归 | 无硬件，只要求能编译 |
| SM75（181 本机） | CPU 算术与跨架构编译 | — |

资源参数（寄存器、SMEM、carveout、时钟）一律由设备属性和实测决定，不沿用其他架构的数字。

### 2.2 单元与必须实测的量

所有单元的吞吐都由 A 册 Task 7 和 C 册 C0 实测。下表只列出要测什么，以及这些数决定什么。

| 单元 | 要测的量 | 决定什么 |
|---|---|---|
| INT8 TC（`m16n8k32` s8→s32） | dense TOPS | RNS 主干的上限 |
| FP16 / BF16 TC | FP32 累加与 FP16 累加**分开测** | 浮点切片和分级尾项是否划算 |
| TF32、FP8、INT4、块缩放 MMA | 可用性（已知答案探针）、吞吐 | 消融项 |
| FP32 FMA | 吞吐、依赖链延迟 | SIMT 切片、多字浮点 |
| INT32 `imad` 低 32 位、`mad.wide`、`mul.hi` | 吞吐 | SIMT 整数切片、IMAD RNS 通道 |
| FP64 FMA | 吞吐 | 所有路线的比较基准 |
| 显存、SMEM 带宽 | GB/s | FP64 屋脊点（§9.1） |
| 并发 | TC 与 FP32 同时跑；FP64 与 TC 同时跑（同 kernel 和跨 stream 两种） | 异构计划能叠加多少 |

### 2.3 不得当作公理的说法

- 「INT8 一定快几倍」：比值取决于格式、累加精度、SKU 和 kernel，以实测为准。
- 峰值相加：TC 与 FP32 FMA 在 SM120 上共享执行管线/数据通路（C0 实测重叠效率约 −5%，并非仅受每拍单发射限制）；INT8、FP16、FP8 共用同一组 TC。原生 FP64 走独立管线，可与 TC 重叠（受 575 W 功耗墙降频影响）。
- 使用结构化稀疏的 2× 峰值：dense 输入不得使用。

### 2.4 显存与 PCIe

输入和输出都留在设备上。消费卡显存有限：s=16 时，8192 方阵的 INT8 全局预编码约 2 GiB，全尺寸 INT32 中间结果约 4 GiB。是全局预编码还是 panel 流式在线编码，由显存预算和操作数的复用次数决定，以实测为准。不沿用 Apple 统一内存「传输免费」的假设。

---

## 3. 总体架构

```mermaid
flowchart TD
    A[C ABI / CBLAS / interposer / 设备端原语] --> B[BLAS 算子语义与块分解]
    B --> C[ProblemDesc + Contract]
    C --> D[GPU 统计：行/列/K 块指数、范数、离群点]
    D --> E[RIR 计划生成 + certifier + 实测代价模型]
    E --> F[kernel 模板库：RNS / 切片 / 多字 / 原生]
    F --> G[重构 + 认证 epilogue + 提交]
    G --> H[设备 C + 异步诊断]
```

| 层 | 职责 |
|---|---|
| Arithmetic | 解码、定点化、RNS、切片、宽整数、重构、舍入、误差界。CPU 参考与 GPU 共用规格（`RESIDUUM_HD` 头文件），不共用为 GPU 特化的低层代码 |
| RIR | 算术计划的数据结构、类型规则、certifier、计划搜索（§5） |
| Kernel | 按 SM 分目录的融合 kernel 模板，由计划参数化。不选契约，也不调用别的 BLAS |
| Runtime | workspace、stream、PreparedMatrix、缓存、回退、诊断 |
| BLAS / Solver | 算子语义、三角区、标量、pivot、迭代改进 |
| 设备端原语 | 在用户 kernel 内调用的 tile 级 FP64 模拟乘法（§9.5） |

模块所有权和检查点见 `docs/FOUNDATION.md`，兼容边界见 ADR-0005。

---

## 4. 数学核心

记号：u = 2^-53；K 为内积长度；q 为定点位数预算；W 为某个单元累加器的精确位宽。

### 4.1 解码与定点化

**解码（L1）。** 有限 binary64 → (sm, e)，值等于 sm·2^e，subnormal 显式支持，禁止静默 flush-to-zero。Inf / NaN 走回退。

**行/列定点化（L2）。** 对行 i 取 $a_i=\max(e_{\max}+1-q,\ \ell_{\min})$，$X_{ik}=\mathrm{RN_{even}}(A_{ik}2^{-a_i})$，用位移和 sticky 实现，不先做 FP64 乘法。若 $e_{\max}+1-q\le\ell_{\min}$，该行 exact，误差为零。列同理。

**二维尺度（Scale2D）。** 尺度按（行 × K 块）取，记 $a_{i,\kappa}$。每个 K 块单独量化、单独计算，块之间在宽整数里按 $2^{a_{i,\kappa}+b_{j,\kappa}}$ 移位相加，结果 exact。这样一个离群值只影响它所在的块。代价是更多尺度元数据和块间移位。

**离群分离（OutlierSplit）。** A = A_dense + A_sparse，每个元素整体归入其中一部分，分解本身 exact。行尺度只由 A_dense 决定。A_sparse·B 用 FP64 或多字计算，误差项 δ 计入总误差界；成本正比于离群值个数 × N。

**扫描成本。** 元数据大小是 O(M+N)，但首次扫描至少要读 O(MK+KN) 个元素。采样只能用来挑候选计划，不能作为严格的精度证明。

### 4.2 RNS / CRT 节点族（Ozaki-II）

取两两互素的模数 $p_0..p_{s-1}$，$P=\prod p_l$，余数居中表示（L5）。

- **唯一重构（L4）：** $P>2KUV$，$U=\max|X|$、$V=\max|Y|$，用宽整数比较。
- **块内精确：** 累加器宽 W、余数绝对值上界 R 时，$K_{\rm safe}=\lfloor(2^W-1)/R^2\rfloor$。每块累加器从零开始，块末精确取模。
- **各通道独立。** 一个计划里，不同模数可以放在不同单元上：

| 载体 | W | 模数规模 | 说明 |
|---|---|---|---|
| INT8 TC | 31 | ≤255 的奇数 | 已核对：s=16 时 P 为 125 位，CRT-E 需要 5 个 uint32 limb，最小 safe_k = 133144，K=64 时 (qA,qB)=(58,59) |
| IMAD 宽乘（CUDA core） | 63 | 约 2^24 | 模数个数远少于 INT8；块末用 Barrett 等方法取模 |
| FP8 / INT4 TC | 由 C1 实测 | 很小 | 只能精确表示很小的整数，所以 s 会很大，作为消融项 |

- **K 很大不是墙：** 分块取模的开销约为 $1/K_c$；K 增大 1000 倍，P 只需多约 10 位，也就是多 1–2 个 INT8 模数。

### 4.3 切片节点族（Ozaki-I）

参考 Ozaki、Ogita、Oishi、Rump 2012 年的矩阵乘法无误差变换（Numer. Algorithms）。本项目用整数切片代替原文的 σ 技巧，数学上等价，且逐位可核对：

$$X=\sum_{p=1}^{d}X_p2^{\beta(d-p)},\quad |X_p|<2^\beta;\qquad \text{块内精确条件：}\ K_c\cdot2^{2\beta}\le2^{W}.$$

- 保留 $p+q\le d+1$ 的三角项，共 $d(d+1)/2$ 个单元 GEMM。被丢掉的项给出逐元素截断界：**当 $d\beta>q$ 时必须采用左对齐切片**（高位满 $\beta$ 位、低位补零），否则尾项相对误差会随 $2(d\beta-q)$ 恶化；即使左对齐，截断界仍含 $(d-1)$ 项叠加因子（ADR-0010 另评估平衡有符号数字 $|X_p|\le 2^{\beta-1}$）。
- 块末把块内和精确并入宽累加器（int64 或多字 FP32）。不并入 FP64，因为 FP64 加法同样是 1/64 速。

| 载体 | W | 备注 |
|---|---|---|
| INT8 TC | 31 | β ≤ 7 |
| FP16 / BF16 / TF32 TC，FP32 累加 | 实测下界（C1） | TC 的 FP32 累加对齐和舍入不是 IEEE 规定的行为（Fasi、Higham、Mikaitis、Pranesh 2021）。超出精确域的项不得称为 exact |
| FP32 FMA（CUDA core） | 24 | FMA 当精确整数乘加器使用 |
| IMAD（低 32 位 / 宽乘） | 31 / 63 | 发射成本由 C0 决定 |
| FP16 累加 | 11 | 精确条件 $2\beta+\log_2K_c\le11$，基本切不出精确片，只能用于 §4.5 的分级尾项 |

**逐元素切分不会让动态范围收窄**：残差和元素同比例缩小，跨的数量级不变。动态范围只能靠 Scale2D 和 OutlierSplit 处理。

### 4.4 多字浮点节点族（EFT）

TwoSum，以及 FMA 实现的 TwoProd（p = a·b，e = fma(a, b, −p)）。FP32×2 约 48 位，FP32×3 目标 ≥53 位。指数范围只有 FP32 的大小，必须先按 2 的幂缩放，低位分量可能下溢。适用场景：逐元素运算、规约、瘦 K、小矩阵。做 GEMM 时，每一步的规约开销高于 SIMT 切片。

### 4.5 分级尾项（GradedTail）

如果某个乘积项的量级上界不超过主项的 $2^{-m}$ 倍，允许用不精确但高吞吐的单元来算（FP16 累加、FP8、块缩放 MMA），误差 δ 显式计入误差界。只在 `BOUNDED` / `FAST_FP64` 契约下可用；`NATIVE_COMPAT` 下禁用，除非另有证明。

### 4.6 重构与舍入

- **CRT-E（L7）：** 增量加权，宽整数累加，避免保存全部余数平面。
- **CRT-G：** Garner 方法，作为独立的 oracle 和备选实现。
- **CRT-F：** 定点 mod-1 方法，只有截断误差合计能证明精确恢复整数时才可用。
- **移位求和：** 用于切片和 Scale2D 的结果合并。
- **多字规约：** 用于多字浮点节点。
- **最终舍入（L8）：** 一次 RNE 打包成 binary64，覆盖 subnormal、进位升阶和上溢。
- **α = 1、β = 0 时**，整数结果到 binary64 全程不用 FP64 算术（L9）。一般的 α/β 默认用 rounded product + native FP64 epilogue（U4）。

### 4.7 误差分解（不得合并成单一相对误差）

总误差 = 输入量化（L10）+ 截断（切片三角）+ 不精确节点的 δ（尾项、离群部分、多字）+ 重构误差（exact 路径为零）+ 输出 RN + α/β epilogue。每一项分别报告。

### 4.8 成本模型与上限

单元 u 上节点 b 的上限为 $\Theta_b=R_u/n_b$（effective FP64 TFLOP/s，不含开销，标注「上限，不是实测」）。$n_b$ 的定义：

| 族 | $n_b$ |
|---|---|
| RNS | s（满足 L3/L4 的最小值，由生成器算出），乘以载体的发射成本 |
| TC 切片 | $d(d+1)/2$ |
| SIMT 切片 | $\tfrac{d(d+1)}{2}(1+f/K_c)$ × 指令发射成本，$\beta=\lfloor(W-\log_2K_c)/2\rfloor$，$d=\lceil q/\beta\rceil$，f 为块末合并的指令数 |
| 多字 | 从 CPU 参考的操作序列里数出的 FP32 指令数 |

**线性和平方的区别。** RNS 的成本随目标位数线性增长：每个 INT8 模数约提供 7.9 位。切片的成本随位数平方增长。所以在动态范围正常的稠密块上，INT8 RNS 是主干；浮点切片只在动态范围或 K 结构让定点方案吃亏的地方补位。这是数学推论，不是沿用 AI 推理的习惯。

**示例（只说明量级）。** 按 Ada 白皮书的吞吐比例粗算（未核对原文；5090 以 C0 为准），各路线上限依次为：INT8 RNS 约 41、INT8 切片约 18、FP16→FP32 切片约 6、FP8 切片约 3、FP32 SIMT 切片约 2–3 TFLOP/s，原生 FP64 为 1.29 TFLOP/s。SIMT 切片在 q≈54、f≈8 时最优 K_c≈64，约 24 条 FP32 指令对应一次 FP64 乘加，上限约为原生的 2.7 倍。

**淘汰规则。** 在某个 K 区间上 $\Theta_b\le R_{\rm FP64}$ 的节点，退出该区间。其余节点全部保留，因为 TC 本来闲着；但同一组 TC 上的不同格式仍然互相竞争，在 TC 内部按效率选格式。

---

## 5. 算术计划 IR（RIR）

详细规则见 ADR-0007，这里给出规范性摘要。

### 5.1 结构

```
ArithmeticPlan {
  Decomposition  decomposition;   // 尺度（行 / 行×K 块）、离群分离、切片、RNS 通道
  ProductNode[]  products;        // 单元 × 分量对 × 块长
  Accumulation   accumulation;    // 公共表示与汇合层级
  Reconstruction reconstruction;  // CRT-E/G、移位求和、多字规约
  Rounding       rounding;        // 一次 RNE 或 native epilogue
  ErrorBound     bound;           // certifier 沿图合成
  Schedule       schedule;        // 节点 → kernel 模板、tile、stream
};
```

计划是可序列化的值，不持有指针、event 或上下文（ADR-0005 §2）。缩写不用 AIR，避免和 Apple Metal 的中间表示混淆。

### 5.2 类型与规则

每条边的类型是（尺度 2^e，整数位宽上界 b，exact 或误差项 δ）。certifier 就是类型检查器：

1. **公共表示**是宽整数定点。多字分支在汇合前要带显式 δ。
2. **RNS 通道**可放在任意单元上。重构前每个通道 exact，满足 L4 才能重构。
3. **按位切分**：各交叉项可分给不同单元，每项 exact，移位相加。
4. **Scale2D**：块间移位相加，exact。
5. **GradedTail**：见 §4.5。
6. **OutlierSplit**：见 §4.1。
7. **精确域**：TC 浮点节点必须满足 C1 实测的 W 条件，否则只能按规则 5 带 δ 使用。
8. **禁止**：余数和位置制部分和不经重构直接相加。

### 5.3 搜索

目标为 $\min T(\mathcal P)$，约束 $E(\mathcal P)\le\varepsilon$、$W(\mathcal P)\le W_{\max}$、唯一重构、不溢出、架构支持。搜索空间受文法限制：只在由规则 1–7 组合出的有限模板族里枚举。

### 5.4 代价

- T 不按节点相加，因为并发不可加。代价来自组合 kernel 的实测，存成离线 autotune 数据库，带 fingerprint，按 `(arch, op, layout, dtype, shape bin, exponent bin, contract, workspace, version)` 作 key。
- 缓存命中只能跳过搜索，每次调用都要对本次输入重新认证。
- 启动时只做快速正确性探针，不测性能。

### 5.5 机会成本

代价按单元分开记。在应用场景里，TC 时间按闲置资源计；CUDA core、FP64 单元、带宽、寄存器、SMEM 按应用实际争用计。FP64 受限的 kernel 在跑时，大部分发射槽和 TC 都空着，往这类 kernel 里融合 TC 计算有可能接近免费，约束主要是寄存器和 SMEM（待 C0 `fp64_plus_mma` 验证）。

### 5.6 执行

执行端是有限个手写融合 kernel 模板，由计划填参数。第一阶段不做任意图的代码生成。

---

## 6. Kernel 设计（以 INT8 RNS 主干为例，其他族同构）

### 6.1 三个变体，由实测决定默认

| 变体 | 输入编码 | 模结果 | 目的 |
|---|---|---|---|
| V0 | 全局预编码 | 每模 GEMM 后单独做 reduce 和 CRT | 最简单的 GPU 正确性基线 |
| V1 | 全局或分组预编码 | CTA 内按模做 MMA 后直接宽整数累加 | 消除全局中间结果 C_p |
| V2 | FP64 tile 按需加载并编码 | 同 V1 | 用重编码换带宽 |

V1 先于 V2。`cp.async` 只负责搬数据，不会顺带完成编码。

### 6.2 循环顺序

output tile → 模数（或切片对）→ K 块 → MMA → 精确块末约减 → 宽整数累加 → 最终 RNE。不做无证明的跨 CTA carry 或 CRT。M1 禁止普通 split-K。

### 6.3 资源

5-limb CRT 状态在每线程 16 个输出时约占 80 个寄存器，模数通道不能全部常驻寄存器。tile 候选从 32×32、64×32 起步。spill、寄存器数、eligible warps、bank conflict 用 `ptxas -v` 和 Nsight Compute 检查。所有数字都以 SM120 实测为准。

### 6.4 CUDA core 与 MMA 重叠

编码（解码、缩放、取余）、块末取模、CRT 进位、epilogue 放在 CUDA core 上，和 MMA 在时间上重叠。在应用场景中，这部分 CUDA core 时间要计入争用成本（§5.5）。

### 6.5 数据布局与复用

Encoded A/B 初始布局为 `[basis][panel][tile]`。PreparedMatrix 带 device、layout、ld、尺度、basis、generation、就绪 event，不能只按指针缓存。显存不够时，先缩小 panel 或模数组，再考虑回退。

---

## 7. Runtime

```cpp
struct ProblemDesc { Op op; DType dtype; Layout layout; int64_t m,n,k,lda,ldb,ldc;
                     Transpose ta,tb; ScalarDesc alpha,beta; DeviceId device; Stream stream; };
struct Contract    { AccuracyPolicy accuracy; double atol, rtol; bool deterministic;
                     SpecialValuePolicy specials; size_t workspace_limit; };
// 计划用 ArithmeticPlan（§5）替代 v0.1 的 KernelPlan 后端编号
```

- 接口：`capability`、`estimate`、`certify`、`workspace`、`enqueue`，以计划节点为单位实现。
- **原生回退**：用专用 cuBLAS handle，显式关闭模拟。它是严格契约下没有任何计划能证明时的最终回退。
- **SyncPlan / FixedPlan**：语义同 B 册 Task 19。FixedPlan 无条件执行原生分支的代价要在文档里写明（FOUNDATION §4）。
- **提交协议**：参数检查 → 认证 → 分配 → 执行 → 单一提交，见 FOUNDATION §4。回退只能发生在提交之前。
- workspace pool、多 stream、graph capture、诊断：沿用 v0.1 §9.3 和 B 册 Task 19。

---

## 8. 数值契约

| 策略 | 含义 | 认证口径（U1–U3 待用户确认） |
|---|---|---|
| `NATIVE_COMPAT`（默认） | 预定义的 FP64 forward error bound，含 $\gamma_K=Ku/(1-Ku)$ 部分 | 第一版充分条件：全部行列 exact；否则回退原生 |
| `BOUNDED` | 用户给 atol / rtol | 逐元素 atol + rtol·‖A_i‖₁‖B_j‖∞ |
| `FAST_FP64` | 显式 opt-in，normalized 1e-14 | 行列范数代理 |
| `CORRECT_ROUND`（研究） | 精确乘积后一次 RNE | 全 exact 时 RNS 路径已满足；一般情形需要 superaccumulator |

- 准确度和可复现性是两个正交字段。`deterministic` 只保证同版本、同架构、同计划、同输入下逐位一致。
- 每个节点在哪些契约下可以认证，写在它的数学 ADR 里。FP32×2 没有专门证明前不得进入 `NATIVE_COMPAT`；GradedTail 只用于 `BOUNDED` / `FAST_FP64`。
- **指标：** $e_{\rm elem}$、$e_{\rm norm}$（以 $S=|A||B|$ 归一）、ULP 的 median / p99 / max、零分母计数、非有限值分类、回退比例。exact 路径必须和 CPU 整数 oracle 一致。MPFR 精度按指数跨度和 K 选取，或用 GMP 精确 dyadic 点积。
- **测试矩阵：** 沿用 v0.1 §7.2，另加：离群值（单点、成列、成块）、行内跨数量级、各节点精确域边界（块长恰好等于上限、超出 1）、TC 数值探针。

---

## 9. 算子路线：按算术强度分工

### 9.1 判据

消费卡原生 FP64 的屋脊点 = FP64 峰值 / 显存带宽，很低，由 C0 实测，粗估约每字节 1 flop。

| 区间 | 算子 | 做法 |
|---|---|---|
| 低于屋脊（带宽受限） | AXPY、SCAL、GEMV、SYMV、TRSV，普通精度的 DOT / NRM2 | 原生 FP64 加访存融合，不做模拟 |
| 高精度契约下的规约 | 补偿、精确、可复现的 DOT / NRM2 | 每元素十几到几十个 flop，变成算力受限：用多字 FP32 或整数长累加器 |
| 高于屋脊 | GEMM、batched、SYRK/HERK、分块 TRSM、LU/Cholesky 的 trailing update、QR 和特征值的分块阶段 | RIR 计划（主战场） |
| 待测 | FP64 FFT、逐元素超越函数、积分核 | 先剖面（Track N） |

### 9.2 BLAS-3 与复数

| 优先级 | 算子 | 思路 |
|---|---|---|
| P0 | DGEMM、strided / batched | 完整 layout / trans / α / β，64 位形状 |
| P1 | ZGEMM | 先 4M，再验证 2M |
| P1 | DSYRK / ZHERK | 只算指定三角，共享编码 |
| P1 | DTRSM / ZTRSM | 块三角求解加 GEMM 更新 |
| P2 | SYMM / HEMM、SYR2K / HER2K | 利用对称结构 |

### 9.3 GPU 常驻求解器

POTRF 先做，GETRF 后做。panel 用原生或经过认证的低精度，trailing update 走 RIR。混合精度迭代改进：残差用原生 FP64 或更高精度的认证路径，按 backward error $\eta$、停滞和迭代上限决定升级或重分解。不把近似分解的吞吐称作 FP64 FLOPS。

### 9.4 Track N：非 GEMM 的 FP64 计算

入口是对用户点名的真实负载做剖面，确认受 FP64 算力限制的 kernel 及其占比。对这些 kernel 提供多字 FP32 逐元素原语（加、乘、FMA、除、sqrt、exp、log 等），每个原语给出相对 MPFR 的 ULP 界。

### 9.5 Track D：设备端 tile 原语

科学计算里 TC 闲着，要让用户自己的 kernel 能直接调用：tile 级 FP64 模拟乘法，形态类似 cuBLASDx。要明确 tile 形状、寄存器和 SMEM 预算、warp 或 block 级调用约定，以及契约怎么声明。kernel 级并发（多 stream、SM 分区）是次要途径。

### 9.6 Persistent RNS（研究支线）

`RnsTensor` 携带 basis、尺度、界。先做 GEMM → AXPY → GEMM 的小图正确性演示。不阻塞主线。

---

## 10. API / ABI

- **设备端 C API**（草案同 v0.1 §9.1）：opaque handle、版本化 struct size、明确的 pointer mode、`get_plan_info` 不触发隐式同步。语义要求：β=0 不读旧 C，α=0 时不访问 A/B，K=0、M/N=0、alias 都要处理。
- **设备端原语 API**（§9.5）：header-only，由 Track D 的 ADR 定稿。
- **LD_PRELOAD interposer**（M3）：显式 opt-in，用 `dlsym(RTLD_NEXT)`，加递归保护，不改调用者 handle 的 math mode，未知状态透传。
- **CBLAS / Fortran host 适配**：只在传输加同步后仍有收益时才走 GPU；LP64 和 ILP64 分开。
- 兼容边界与演进规则见 ADR-0005。

---

## 11. 仓库结构（在 v0.1 §10 基础上的增量）

```text
src/arithmetic/{quantize,rns,crt,rounding,bounds,slice,multiword,scale2d}/
src/rir/{plan,certify,search,serialize}/
src/kernels/{common,sm120,sm89,sm86}/{rns,slice,multiword,encode,crt}/
src/kernels/native/
src/device/                      # 设备端原语（Track D）
src/{dispatcher,runtime,blas,solver,interpose}/
benchmarks/micro/                # Task 7 + C0
tools/fingerprint/               # Task 6 + C1（TC 数值探针）
tools/report/{metrics,ceilings}.py
```

---

## 12. 基准与门禁

- **口径：** real 用 2MNK/t，complex 用 8MNK/t，只报 effective FP64 TFLOP/s，不同单元的 TOPS 不得混报。每个点报告 median / p10 / p90、显存峰值、回退比例、误差、实际执行的计划。
- **分段测：** 纯 MMA、单节点 GEMM、编码、重构、完整设备链、API 端到端、主机传输端到端、预编码复用、混合计划。
- **应用级测量：** 在应用里替换前后各测一次端到端时间；并发情况下另报原应用 kernel 被拖慢了多少。

| 门禁 | 验收条件（proposed 工程门禁，不是已达成的指标） |
|---|---|
| G0 算术 | 所有 exact 重构和舍入 oracle 一致；越界计划被拒；量化界成立 |
| G1 单节点 | 每种乘积节点 ≥ 同单元实测同形基线的 80%（SIMT 以 FP32 / IMAD roofline 为参照） |
| G2 融合 | 没有全尺寸中间结果落地、没有显著 spill，融合对非融合有净收益 |
| G3 正确 | 每个节点、每个计划，在声明支持的契约用例上全部通过 |
| G4 竞争力 | 每个形状上「已认证的最快计划」对最强同精度基线：至少两个大尺寸稳定领先 ≥10%（探索目标） |
| G5 ABI | transpose、layout、标量、stream、graph、回退、错误注入 |
| G6 求解器 | residual、backward error、失败升级正确，端到端优于至少一个匹配基线 |

---

## 13. 里程碑与施工计划映射

| 里程碑 | 内容 | 施工计划 |
|---|---|---|
| M0 | 仓库、G0 算术、fingerprint、roofline、对抗基线 | A 册 Task 0–8（0–6 已交付，验收待做）；C 册 C0–C3 |
| M1 | INT8 RNS 单内核证明（V0 / V1，SM120） | A 册 Task 9–15 |
| M1′ | 其他节点族的 CPU 参考和 GPU 内核，按 C2 排序 | C 册 C4–C6 |
| M2 | 生产 DGEMM、RIR planner、runtime、C ABI | B 册 Task 16–23 + C 册 C7 |
| M3 | interposer、CBLAS / Fortran | B 册 Task 24–25 |
| M4 | BLAS-3、复数、SM89 / SM86 | B 册 Task 26–30 |
| M5 | GPU 常驻 LAPACK | B 册 Task 31–33 |
| M6 | Track N、Track D、应用接入、研究支线 | C 册 Track N / D，B 册 M6 |

## 14. 研究问题

1. **异构算术计划：** 类型化 IR 加 certifier，能否在消费卡上自动组合出已认证、且快于任何单一方案的计划。
2. **硬件原生的重构融合：** 模数和切片对作为 MMA 内核的一等调度维度。
3. **闲置 TC 的应用级收益：** 设备端原语融合进 FP64 受限 kernel 的实际收益。
4. **按摊销算的 BLAS：** PreparedMatrix 和跨调用复用元数据后，盈亏平衡点怎么变。
5. **GPU 常驻求解器：** 低精度 panel、认证 update 与高精度改进的组合。

在完成 prior-art review 之前，不对外宣称 novelty。

## 15. 风险

| 风险 | 对策 |
|---|---|
| cuBLAS、GEMMul8 已经很快 | 同精度对比；差异化落在消费卡多单元计划和设备端原语 |
| 混合执行收益被资源竞争吃掉 | C0 并发探针；收益不成立就只保留重叠编码和通道分单元 |
| TC 浮点累加不是 IEEE 行为 | C1 实测 W；超出精确域只能带 δ 使用 |
| 宽动态范围让定点方案吃亏 | Scale2D、OutlierSplit、浮点切片 |
| 融合导致 spill | 小 tile、串行模数、SMEM 中间态，由 NCU 定夺 |
| 计划搜索空间爆炸 | 文法限制加有限模板 |
| 工具链或驱动不匹配 | 锁定版本，不改环境（A 册 E7） |
| 范围爆炸 | 主线顺序：DGEMM 正确 → INT8 RNS 融合净收益 → 其他节点按 C2 排序 |

**2026-12-16 讨论中已纠正的说法**（依据见 ADR-0007 §6）：大 K 会让 INT8 吞吐腰斩；FP16 累加分块后可以精确；逐元素切分后残差动态范围收窄；FP32 与 TC 能同时满速；FP32 三字浮点 GEMM 快 4–8 倍（粗算约 2 倍）。

## 16. 参考资料（设计输入，不代表已复现）

- Ozaki, Uchino, Imamura, *Ozaki Scheme II*, arXiv:2504.08009；DOI 10.1177/10943420261467787
- Ozaki, Ogita, Oishi, Rump, *Error-free transformations of matrix multiplication by using fast routines of matrix multiplication and its applications*, Numer. Algorithms, 2012
- Fasi, Higham, Mikaitis, Pranesh, *Numerical behavior of NVIDIA tensor cores*, PeerJ Computer Science, 2021
- BF16x9：arXiv:2605.16617；TF32x3：arXiv:2203.03341；NVIDIA blog *Unlocking Tensor Core Performance for Machine Learning Interatomic Potentials*
- RIKEN-RCCS GEMMul8；Metal-Ozaki-FP64（SHA 42d221079d2de4ca404993c8797625a2da1c5603）
- NVIDIA cuBLAS 13.4.2 文档、CUDA Toolkit release notes、PTX ISA（m16n8k32 fragment）、CUTLASS 文档

文献条目在实际引用前，由施工方在 `docs/PROVENANCE.md` 登记并核对。

---

## 附录 A：v0.1 → v0.2 章节对照

| v0.1 | v0.2 | 变化 |
|---|---|---|
| §0 项目定义 | §0 | 目标改为「FP64 加速、有啥用啥」，加入用户原话 |
| §1 现状 | §1 | 补 BF16x9 只面向数据中心卡 |
| §2 硬件模型 | §2 | 首发改为 SM120；单元表扩展到全部单元；补「不得当作公理」 |
| §3 架构 | §3 | 加 RIR 层和设备端原语层 |
| §4.1–4.5 数学 | §4.1、4.2、4.6、4.7 | 加 Scale2D、OutlierSplit；RNS 载体扩展到 IMAD、FP8 |
| §6.1 Path B | §4.3 | 切片族泛化到 TC 浮点、FP32、IMAD |
| §6.1 Path D | §4.4 | 多字浮点升为一等节点，仍受契约约束（ADR-0006） |
| — | §4.5、§4.8 | 新增分级尾项、成本模型与上限 |
| §5 M1 kernel | §6 | 基本保留；加 CUDA core 重叠 |
| §6 Runtime | §5、§7 | KernelPlan 后端编号改为 ArithmeticPlan |
| §7 契约 | §8 | 加每节点的可认证性 |
| §8 算子路线 | §9 | 改为按算术强度分工；加 Track N、Track D |
| §9 API | §10 | 加设备端原语 API |
| §10 仓库 | §11 | 加 `rir/`、`device/`、新算术目录 |
| §11 基准门禁 | §12 | G1–G4 按节点和计划判定；加应用级测量 |
| §12 里程碑 | §13 | 映射到 A / B / C 册 |
| §13 研究问题 | §14 | 加异构计划、闲置 TC |
| §14 风险 | §15 | 加已纠正说法 |
| §15 参考 | §16 | 加 Ozaki 2012、Fasi 2021、BF16x9 / TF32x3 |
