# RESIDUUM 施工计划稿 v0.1 — A 册：总则 + M0 + M1

> **给施工方（人或 agent）：** 本计划只写规格：文件、接口签名、行为约定、必测用例（输入 → 期望）、验收判据。**不提供实现代码**，实现由施工方完成，Claude 负责按本计划逐条验收。步骤用 `- [ ]` 勾选跟踪。
> B 册（M2–M6）：`docs/plans/2026-12-16-residuum-construction-plan-B-m2-m6.md`。总则（必读、Global Constraints、工程约定、D/U 项）只在 A 册写一次，B 册同样适用。
> **2026-12-16 范围扩展：** 用户要求所有计算单元都作为 FP64 加速后端，见 [ADR-0006](../adr/0006-scope-fp64-acceleration-all-units.md) 与 [C 册](2026-12-16-residuum-construction-plan-C-fp64-backends.md)。GC13 与 B 册 Task 18/20 按 C 册调整。

**Goal：** 按设计稿把 RESIDUUM 从空目录推进到：算术层可证（G0）→ 单模 INT8 MMA 内核（G1）→ 融合 CRT 内核（G2）→ M1 支持域的 DGEMM（G3）→ 生产 DGEMM 与调度器（G3/G4）→ interposer（G5）→ BLAS-3/复数 → 设备端求解器（G6）。每个 Task 都有可验收的交付物；设计稿规定"按测量选择"的地方，本计划只规定实验矩阵和报告格式，不预设赢家。

**Architecture：** 设计稿 §3 的四层：Arithmetic（host/device 共用的头文件规格 + CPU 实现）→ Kernel（按 SM 分目录）→ Runtime（plan / workspace / fallback）→ BLAS/Solver。CPU 上先把数学做到逐位可核对，GPU 每一段（scan、encode、单模 GEMM、CRT、pack）都必须与 CPU 规格**逐位一致**，然后才谈性能。

**Tech Stack：** C++20 + CUDA C++、C11 public headers、CMake + Ninja、GMP/MPFR（仅 CPU oracle）、Python 3 + NumPy（仅生成器 / 参考 / 分析）、CUTLASS/CuTe（锁定 commit，见 D4）、cuBLAS（基线与 Path C fallback）、Nsight Compute。

**Spec：** `/home/ruigengji/RESIDUUM/RESIDUUM_design.md`（RFC 0001 v0.1）。本计划里的 `§x` 一律指设计稿章节。

**环境事实（2026-12-16 只读核对，不是规定）：**

| 机器 | GPU | 工具链 | 缺什么 |
|---|---|---|---|
| fulda（`ssh cyanus@192.168.4.199`） | RTX 5090 32607 MiB，compute cap 12.0，驱动 615.71.09 | CUDA 13.4.2 在 `/usr/local/cuda-13.4`（cuBLAS 13.8.0.4，带 `ncu`、`compute-sanitizer`）；g++ 14.3.1；Python 3.12.14；24 核 / 62 GB；能看到 NFS `/home/ruigengji/RESIDUUM` | `nvcc` 不在 PATH；没有 `cmake`、`ninja`；没有 `/usr/include/gmp.h`、`mpfr.h` |
| 181（本机 kasuga01） | RTX 2080 Ti 11 GB，compute cap 7.5 | CUDA 13.5.37 在 `/opt/cuda`（cuBLAS 13.10.0.20）；gcc 16.2.1；cmake 4.5.1；~~ninja~~（2026-12-16 验收时核对：181 没有 ninja，`cpu-181` 用 Unix Makefiles）；`/usr/include/gmp.h`、`mpfr.h`；Python 3.14.10 + numpy 2.5.5 | Python 没有 gmpy2、mpmath、pytest；没有 CUTLASS |

机器表里没有 RTX 4090（SM89）和 RTX 3090（SM86）。

---

## 必读（开工前全部读完）

| 文件 | 为什么读 |
|---|---|
| `RESIDUUM_design.md` 全文 | 唯一设计依据 |
| 本计划 A 册总则 | 任务边界、接口名、判据、D/U 项 |
| 设计稿 §4、§5.3、§7 | 写任何代码前重读：数学定义、循环顺序、契约与指标 |
| `tools/reference/residuum_ref/`（验收方 Python 参考，见"验收方资产"） | 算术规格的可执行版本；逐位对照的对象 |
| Ozaki–Uchino–Imamura, Ozaki Scheme II（§15 第一条） | Path A 的数学来源；只读论文，不抄实现（§1.1） |

---

## 决策项

### 已定

- **D1 首发 GPU 平台 = fulda 的 RTX 5090（SM120）。** 用户 2026-12-16 原话："fulda 不是有 5090嘛"。设计稿写的首发是 4090（SM89），本计划改为：所有 GPU Task 的首发架构目录是 `src/kernels/sm120/`；`sm89/`、`sm86/` 在有硬件之前只要求**能编译**（`-arch=sm_89` / `sm_86` 通过），按 §10"无硬件时仅声明编译状态，不称运行支持"。设计稿里针对 Ada 的数字（64K registers/SM、100 KiB SMEM/SM）不得照搬到 SM120，一律以 Task 6 的设备属性查询和实测为准。
- **D2 CPU 侧工作（算术层、oracle、生成器）在 181 上做**，因为 181 有 GMP/MPFR 头文件、cmake、ninja，fulda 没有。

### 待定（施工到对应 Task 前必须由用户拍板；没拍板就停在该 Task 之前，其余照做）

| 编号 | 问题 | 卡住哪些 Task | 建议 |
|---|---|---|---|
| D3 | fulda 上没有 cmake / ninja，`nvcc` 不在 PATH。怎么在 fulda 构建？（不允许擅自装东西 / 改环境） | Task 6 起所有 GPU Task | 用户在 fulda 提供 cmake ≥ 3.26 与 ninja（装在哪由用户定）；`CMAKE_CUDA_COMPILER` 显式指向 `/usr/local/cuda-13.4/bin/nvcc`，不改 PATH、不改 alternatives |
| D4 | CUTLASS 锁哪个 commit、放哪 | Task 7、9 起 | `third_party/cutlass/` 浅克隆固定 tag，SHA 记入 `docs/PROVENANCE.md`；需要用户同意 git clone |
| D5 | GEMMul8 基线：克隆位置、版本、是否允许在 fulda 构建 | Task 8 | `third_party_baselines/GEMMul8/`（不进主库构建图），SHA 记入 PROVENANCE |
| D6 | 许可证 Apache-2.0（设计稿"待确认"） | Task 0 的 LICENSE | 用户确认前不放 LICENSE 文件，只在 README 写"许可证待定" |
| D7 | `git init`、提交节奏 | Task 0 | git 命令一律先问用户；施工方每个 Task 结束写 `.commit_drafts/` |
| D8 | "最新 cuBLAS 基线"用哪个版本：fulda 现有 13.4.2（cuBLAS 13.8.0.4），181 有 13.5.37 但 181 的 GPU 是 SM75 | Task 8、G4 | 基线先用 fulda 的 13.4.2 并在报告里写明版本；13.5 基线等用户决定是否在 fulda 并排装一套 |
| D9 | 4090 / 3090 何时有 | Task 26（移植回归） | 无硬件则只保留编译状态 |

---

## Global Constraints（每个 Task 都隐含遵守；引号内是设计稿原文）

1. "RN 为整数 nearest-even rounding，不先用 FP64 乘法近似再取整。"（§4.1）整数化只能用 sign/exponent/significand 解码 + shift/sticky。
2. "显式支持 subnormal 或在 M1 对其 fallback。禁止静默 flush-to-zero。"（§4.1）本计划选**显式支持**（验收方参考已实现）。
3. "采样只可选择候选计划，不能单独作为严格精度证明。"（§4.1）
4. "上界乘积也要使用宽整数或保守 log2 界，不允许其自身溢出。"（§4.2）
5. "不能用 saturating MMA 掩盖 overflow。"（§4.3）PTX 指令串里不得出现 `.satfinite`。
6. "总误差包含：输入量化、模运算/CRT（exact path 应为零）、输出 RN 及 alpha/beta epilogue 误差。不得混为单一相对误差。"（§4.4）
7. "禁止把近似结果误称 exact。"（§4.5）CRT-F 不在 M0–M2 范围内。
8. "V1 应先于 V2"；"应保留 V0/V1/V2，让实测决定默认策略。"（§5.1）
9. "尾部 predication 不允许 warp 部分 lane 跳过 MMA。"（§5.2）
10. "不跨 CTA 做无证明的 carry/CRT。M1 禁止普通 split-K"（§5.3）
11. "不能只按指针缓存，指针复用或内容修改会产生静默错误。"（§5.4）
12. "缓存不等于跳过本次输入证明。"（§6.2）
13. "绝不默认替代 C。"（§6.1，指 Path D 不能当 fallback）
14. "不要为了估计条件数而给每次 DGEMM 加 O(N³) 分解。"（§6.1）
15. "任何正确性失败不得用平均误差或性能掩盖。"（§7.2）
16. "beta=0 不读旧 C（包括未初始化内存）"（§9.1）
17. "fallback 只发生在未提交输出前"（§9.2）
18. "不修改调用者 handle 的 math mode。未知状态直接透传。"（§9.2）
19. "报告 effective FP64 TFLOP/s，而不是 INT8 TOPS 混用。"（§11）
20. "不把结构化稀疏峰值用在 dense 输入，也不把这个上限当作实测。"（§11）
21. "不引入 macOS 构建、Metal shader、DYLD hook。""不复制第三方实现作为新库的隐含依赖。"（§1.1）每个参考来源登记到 `docs/PROVENANCE.md`。
22. "若固定 CTA 融合 spill 严重，采用 smaller tile、modulus grouping 或 SMEM 中间态，不允许为'单 kernel'牺牲净性能。"（§12 M1）
23. "阈值均是 proposed 工程门禁，不是目前已达成的指标。"（§11）任何文档、README、日志都不得把未实测的数字写成结果。

**工程约定（本计划规定）：**

- **E1 正确性判据只有三种，不许自创第四种：**
  - (a) **逐位一致**：整数量（定点整数、residue、CRT 结果、limb）以及"同一规格的两种实现"（CPU vs GPU、V0 vs V1 vs V2、CRT-E vs CRT-G）的输出位模式必须完全相同。这是整数算术，没有容差。
  - (b) **认证界**：浮点输出对精确参考 $C^*$ 的误差按 §4.4 的界核对（定义见 Task 4），界本身由精确有理数/整数算出。
  - (c) **设计稿给出的门禁数字**：G1 的 ≥80%、G4 的 ≥10%、`FAST_FP64` 的 normalized 1e-14。除此之外不设数值阈值。
- **E2 性能数字的报告格式**（§11）：每个点报告 median / p10 / p90、重复次数、warmup 次数、计时方法（CUDA event）、显存峰值、实际执行计划。"A 比 B 快 x%"的判定写法：`median(B)/median(A) ≥ 1+x` **且** A 的 [p10,p90] 与 B 的 [p10,p90] 不重叠。重复次数由施工方按实测抖动定并写进 `docs/bench_protocol.md`；抖动大到区间重叠就如实报"未分出胜负"。
- **E3 机时**：任何单次运行预计超过 5 分钟、或要占 fulda 的 GPU 做正式基准，先交计划表（命令、机器、资源、预计耗时及依据、能否续跑、输出目录），等用户说"跑"。性能基准要独占 GPU；正确性测试不用。
- **E4 产物位置**：实验产物放 `experiments/<日期>_<主题>/`（`config.json`、`results.csv`、`run.log`、fingerprint JSON）。不写 `/tmp`。大量小文件的批量产物先写本地盘再打包回 NFS。
- **E5 日志**：`run.log` 每行带墙钟时间戳，有 START/END 和总耗时。
- **E6 测试分层**：`ctest -L unit`（CPU，秒级，无 GPU）；`ctest -L gpu`（需要 GPU，单个测试 < 60 s）；长扫描、基准不进 ctest，是 `benchmarks/` 下带日志的脚本。单元测试通过不算性能或大规模正确性证据。
- **E7 环境**：不建、不改任何 mamba 环境；不往系统装东西。缺工具时停下报告缺什么。Python 只用系统 `python3` + 已有的 numpy，测试用标准库 `unittest`（181 上没有 pytest）。
- **E8 续跑**：长扫描重跑同一命令时按 `results.csv` 已有行跳过，不用 hash。
- **E9 host/device 共用规格**：算术层核心函数写成同时可在 host 与 device 编译的头文件（`RESIDUUM_HD` 宏在 CUDA 下展开为 `__host__ __device__`）。CPU 测试直接测这些头文件，GPU 逐位一致因此有同源保证；GPU 专用的低层优化版本（PTX carry chain 等）必须另有逐位对照测试。这不违反 §3"不共享为 GPU 特化的低层代码"：共享的是规格级的可移植 C++，GPU 特化版本单独放 `src/kernels/`。
- **E10 每个 Task 结束**：更新 `docs/STATUS.md`（当前在哪、下一步、指针），写 `.commit_drafts/<日期_时间>_<主题>.md`。

---

## 验收方资产（已存在，施工方只读、不得修改；有异议报告给用户）

`tools/reference/residuum_ref/`、`tools/generate_basis/generate_basis.py`、`tests/integer_oracle/test_arithmetic.py`、`src/arithmetic/rns/generated/basis_s02..s24.json` + `basis_tables.h`。2026-12-16 由验收方写成，`python3 -m unittest discover -s tests/integer_oracle` 25 项通过（3 s）。它们是 §4 的可执行规格和独立 oracle：

| 模块 | 内容 |
|---|---|
| `binary64.py` | `decode(bits) -> (sm, e)`；`pack_rne(z, e) -> bits`；`pack_rne_ref`（靠 CPython 正确舍入的 int/int 除法的独立 oracle） |
| `quantize.py` | `rn_scale(sm, sh)`；`quantize_vector(dec, q) -> (ints, a, exact)` |
| `rns.py` | `generate_moduli(s)`；`Basis`（P、权重、Garner 逆元、`crt_e_limbs`、`safe_k`）；`modular_gemm`（INT32 分块语义参考） |
| `crt.py` | `crt_e`、`crt_g` |
| `gemm.py` | `exact_gemm_bits`（$C^*$）；`plan_bits`；`emulated_gemm`（Path A 全流水线）；`quantization_bound`；`ulp_distance` |
| `gen.py` | uniform、hpl_like、phi、row_col_scaled、cancellation、sparse |

已由生成器算出的事实（不是设计稿的估算）：s=16 的模数为 `[255,253,251,247,241,239,233,229,227,223,217,211,199,197,193,191]`，P 为 125 bits，CRT-E 加权和上界 $P\sum(p_l-1)$ 需要 **5 个 uint32 limb**；全部模数的最小 `safe_k` = 133144（p=255，R=127）；K=64 时 `plan_bits` 给出 (qA,qB)=(58,59)。

---

## 锁定的数学定义（施工方实现必须与之逐位一致）

**L1 解码。** 有限 binary64 位模式 → `(sm, e)`，值 $= sm\cdot2^{e}$。normal：$|sm| = \text{frac} + 2^{52}$，$e=\text{expfield}-1075$；subnormal：$|sm|=\text{frac}$，$e=-1074$；±0 → `(0,0)`。Inf/NaN 不属于 Path A，走 fallback。

**L2 行/列定点化。** 对一行的非零元素，$e_{\max}=\max\lfloor\log_2|x|\rfloor$，$\ell_{\min}=\min$（各元素最低置位 bit 的指数）。给定位数预算 $q$：
$$a=\max(e_{\max}+1-q,\ \ell_{\min}),\qquad X_k=\mathrm{RN_{even}}(x_k\,2^{-a}),\qquad \text{exact}=(e_{\max}+1-q\le\ell_{\min}).$$
全零行：$a=0$、$X=0$、exact。性质：$|X_k|\le2^{q}$，$|X_k2^{a}-x_k|\le2^{a-1}$，exact 行误差为 0。

**L3 位数预算（M1 固定规则；M2 的 planner 可以换，但必须仍满足 L4）。** $\text{cap}=\lfloor(P-1)/(2K)\rfloor$，$t=\text{bitlen}(\text{cap})-1$，$q_A=\lfloor t/2\rfloor$，$q_B=t-q_A$；$q_A<1$ 则拒绝计划。

**L4 唯一重构认证。** 用实际 $U=\max|X|$、$V=\max|Y|$ 以宽整数核对 $P>2KUV$；不成立即拒绝（加 basis 或 fallback）。

**L5 residue。** 居中代表元 $r\in[-(p-1)/2,(p-1)/2]$，存为 int8；模 GEMM 的输出为 canonical $[0,p)$。

**L6 INT32 分块。** 每模 `safe_k[l]`$=\lfloor(2^{31}-1)/R_l^2\rfloor$，$R_l=(p_l-1)/2$；实际 chunk 取不超过它且按 MMA 的 K 步长对齐的值；每个 chunk 的 accumulator 从零开始，精确约减后模加进 residue accumulator。

**L7 CRT-E。** $w_l=(P/p_l)\cdot((P/p_l)^{-1}\bmod p_l)\bmod P$；$S=\sum_l r_lw_l$（canonical $r_l$），$S<P\sum(p_l-1)$；$z=S\bmod P$，$z>(P-1)/2$ 则 $z\leftarrow z-P$。

**L8 RNE 打包。** `pack_rne(z, e)`：$z=0\Rightarrow+0$。否则 $n=\text{bitlen}|z|$，$\text{top}=n-1+e$，$t=\max(\text{top}-52,-1074)$，把 $|z|$ 按 $2^{t-e}$ 对齐成整数 $q$（右移时 round-half-even，含 sticky），$\text{mag}=((t+1074)\ll52)+q$，$\text{mag}\ge\texttt{0x7FF}\ll52$ 则为 Inf，最后并上符号位。该式自动覆盖 subnormal、进位升阶、舍入后上溢。

**L9 输出。** M1（alpha=1，beta=0）：$\widehat C_{ij}=\texttt{pack\_rne}(Z_{ij},\,a_i+b_j)$，全程无 FP64 算术。

**L10 认证量化界（逐元素，精确有理数）。**
$$\text{bound}_{ij}=\epsilon^A_i\sum_k|B_{kj}|+\epsilon^B_j\sum_k|A_{ik}|+K\,\epsilon^A_i\epsilon^B_j,\qquad \epsilon^A_i=\begin{cases}0&\text{行 }i\text{ exact}\\2^{a_i-1}&\text{否则}\end{cases}$$
（$\epsilon^B_j$ 同理。）必须成立：$|Z_{ij}2^{a_i+b_j}-(AB)_{ij}|\le\text{bound}_{ij}$；输出再多一次 RNE，即 $|\widehat C_{ij}-(AB)_{ij}|\le\text{bound}_{ij}+\tfrac12\mathrm{ulp}(\widehat C_{ij})$（上溢为 Inf 的元素单独计数，不套这个式子）。

---

## Review Focus（普通测试容易漏、验收会专门查的输入，按可能性排序）

1. **`|X| = 2^q` 恰好取到**：一行最大元素舍入后进位到 $2^q$。L3/L4 的推导允许 $U\le2^q$；实现若按 $U<2^q$ 分配位宽会错一位。
2. **CRT 结果在 $\pm(P-1)/2$ 邻域与 0 邻域**：居中判断差一、$S\bmod P$ 的多 limb 比较与借位。
3. **chunk 边界**：K 恰为 chunk 的整数倍、差 1、chunk 不是 MMA K 步长的倍数；极值同号 residue 填满 INT32。
4. **尾部 tile**：M、N、K 都不是 tile 尺寸的倍数（含 M=1、N=1、K=1），padding 里的垃圾不得进入结果，也不得越界写（canary）。
5. **全零行 / 全零列 / 全零矩阵 / -0.0**：$a=0$ 约定；输出必须是 +0（L8），不是 -0 或 NaN。
6. **subnormal 输入与 subnormal 输出**：`a_i+b_j` 低到 -2148 附近时 pack 的移位量超过 limb 宽度。
7. **指数和上溢**：`a_i+b_j` 大到结果为 Inf；pack 不得环绕成有限值。
8. **行内指数跨度超过 q**：小元素被量化成 0 或 ±1；量化界仍须成立。

---

## 文件结构总览（§10 的子集，按 Task 落地）

```text
RESIDUUM/
├── CMakeLists.txt, CMakePresets.json            Task 0
├── README.md                                    Task 0
├── docs/
│   ├── STATUS.md                                Task 0 起每个 Task 更新
│   ├── PROVENANCE.md, adr/0001-non-fork.md      Task 0
│   ├── adr/0002-first-platform-sm120.md         Task 0（记录 D1）
│   ├── bench_protocol.md                        Task 8
│   └── contracts.md                             Task 14（M1 支持域）→ B 册扩充
├── include/residuum/{version.h}                 Task 0；其余头文件见 B 册
├── src/arithmetic/
│   ├── common/hd.h                              Task 1  RESIDUUM_HD 宏
│   ├── rounding/binary64.h                      Task 1
│   ├── quantize/quantize.h                      Task 2
│   ├── rns/{basis.h, residue.h}                 Task 3
│   ├── rns/generated/                           已存在（验收方资产）
│   ├── crt/{wide_uint.h, crt_e.h, crt_g.h}      Task 3
│   ├── bounds/{plan_bits.h, certify.h}          Task 4
│   └── reference/gemm_ref.{h,cpp}               Task 4  CPU Path A 全流水线
├── src/kernels/
│   ├── common/{device_caps, launch}.*           Task 6
│   ├── sm120/encode/                            Task 9
│   ├── sm120/int8_gemm/                         Task 10
│   ├── sm120/crt_v0/                            Task 11
│   ├── sm120/crt_fused/                         Task 12
│   └── native/                                  Task 8（cuBLAS 封装，基线与 fallback 共用）
├── tools/
│   ├── reference/, generate_basis/              已存在（验收方资产）
│   ├── golden/dump_golden.py                    Task 1
│   ├── fingerprint/                             Task 6
│   └── report/metrics.py                        Task 14
├── tests/
│   ├── integer_oracle/                          已存在 + golden/（Task 1–4）
│   ├── mpfr_oracle/                             Task 4
│   └── gpu/                                     Task 9–14
└── benchmarks/
    ├── micro/                                   Task 7
    ├── baselines/                               Task 8
    └── gemm/                                    Task 10–15
```

---

# M0 — Foundation & adversarial baselines

## Task 0：仓库骨架

**文件：** `CMakeLists.txt`、`CMakePresets.json`、`README.md`、`include/residuum/version.h`、`docs/STATUS.md`、`docs/PROVENANCE.md`、`docs/adr/0001-non-fork.md`、`docs/adr/0002-first-platform-sm120.md`。

**行为约定：**
- CMake 选项：`RESIDUUM_ENABLE_CUDA`（默认 OFF 时只构建 CPU 算术层和 CPU 测试，§10"CPU CI 无 GPU 也能跑数学 oracle"）、`RESIDUUM_CUDA_ARCHS`（默认 `120`；可加 `89;86` 做仅编译检查）、`RESIDUUM_ENABLE_ORACLE`（需要 GMP/MPFR；找不到时该选项报清楚的配置错误，不静默跳过）。
- Presets：`cpu-181`（无 CUDA，有 oracle）、`gpu-fulda`（CUDA，`CMAKE_CUDA_COMPILER=/usr/local/cuda-13.4/bin/nvcc`，无 oracle）、`compile-only-sm89-sm86`。
- `version.h`：`RESIDUUM_VERSION_{MAJOR,MINOR,PATCH}` = 0.0.0。
- README 第一屏写明：状态 = 施工中、无任何已测性能；许可证待定（D6）。
- `PROVENANCE.md` 表头：来源 / 是否复制 / commit SHA / 许可 / 修改路径（§1.1）。首批登记：Ozaki-II 论文（未复制）、验收方 Python 参考（本仓库原创）。
- 不放 LICENSE（D6）；不执行任何 git 命令（D7）。

**必测：**
- [ ] 181：`cmake --preset cpu-181 && cmake --build --preset cpu-181 && ctest --preset cpu-181 -L unit` 配置、构建、运行成功（此时只有一个占位测试：`version.h` 的宏可被 C11 与 C++20 编译单元包含）。
- [ ] 181：`RESIDUUM_ENABLE_ORACLE=ON` 且人为把 GMP 路径指空 → 配置阶段报错并指出缺 GMP。

**验收：** 上述两条的命令与输出贴在交付说明里；目录与"文件结构总览"一致；ADR-0002 逐字引用 D1 的用户原话与日期。

---

## Task 1：binary64 解码与 RNE 打包（C++，host/device 共用）

**文件：** `src/arithmetic/common/hd.h`、`src/arithmetic/rounding/binary64.h`、`tools/golden/dump_golden.py`、`tests/integer_oracle/golden/pack_rne.txt`、`tests/integer_oracle/test_binary64.cpp`。

**接口（签名锁定，命名空间 `residuum::arith`）：**

```cpp
enum class FpClass : uint8_t { Zero, Subnormal, Normal, Inf, NaN };
RESIDUUM_HD FpClass classify(uint64_t bits);

struct Decoded { int64_t sm; int32_t e; };          // 值 = sm * 2^e；仅对有限输入有定义
RESIDUUM_HD Decoded decode(uint64_t bits);           // L1

// |z| 以 little-endian uint32 limbs 给出，neg 为符号；返回 binary64 位模式（L8）
RESIDUUM_HD uint64_t pack_rne(const uint32_t* limbs, int nlimbs, bool neg, int32_t e);
```

**行为约定：** L1、L8。`pack_rne` 对 `nlimbs` ∈ [1, 8]、`e` ∈ [-4400, 2200] 必须正确（范围依据：两个 binary64 的 `a_i+b_j` 最小约 2×(-1074-64)，最大约 2×1024；留出 limb 数带来的余量）。函数体内不得出现 `double`/`float` 运算、不得调用 `ldexp`/`frexp`。

**golden 格式**（`dump_golden.py` 调用 `residuum_ref` 生成，文本，每行一个用例，字段空格分隔，整数用十六进制）：`pack_rne.txt` 每行 `neg nlimbs limb0..limb{n-1} e expected_bits`。固定 seed，用例数与分布写在文件头注释里；必须包含下面"必测"里点名的全部定向用例。

**必测（输入 → 期望）：**
- [ ] 往返：随机 64-bit 位模式（≥ 1e5 个，含全部 subnormal 段抽样）→ `pack_rne(decode(bits)) == bits`（零除外，-0 → +0）。
- [ ] `pack_rne(2^53+1, e=0)` → `2^53`；`(2^53+3, 0)` → `2^53+4`；`(4·(2^53+1)+1, -2)` → `2^53+2`（sticky 破平局）；`(2^54-1, 0)` → `2^54`。
- [ ] `(1,-1074)` → bits `0x1`；`(1,-1075)` → `0x0`；`(3,-1075)` → `0x2`；`(3,-1076)` → `0x1`；`(-1,-1074)` → `0x8000000000000001`；`(2^53-1,-1075)` → `0x0010000000000000`。
- [ ] `(1,1024)` → `+Inf`；`(-1,1024)` → `-Inf`；`(2^53-1, 971)` → `DBL_MAX`；`(2^54-1, 970)` → `+Inf`；`(0, 任意)` → `+0`。
- [ ] 跨 limb：`|z| = 2^32-1, 2^32, 2^64-1, 2^64, 2^96+1, 2^160-1` 配 `e ∈ {-200,-64,-33,-32,-31,0,31}`，全部与 golden 一致。
- [ ] golden 全量（≥ 4e4 条随机，位宽 1–200 bits，`e` ∈ [-1300, 1100]）逐位一致。
- [ ] 同一批用例在 C++ 测试内部再用 GMP `mpz` → `mpfr_set_z_2exp` + `mpfr_subnormalize`（RNDN，53 bit，emin 设为 binary64）算一遍，逐位一致（第二个独立 oracle，§4.5 "CPU 参考用 GMP/MPFR 与整数实现交叉核对"）。

**验收：** E1(a)。`ctest -L unit` 输出贴出；验收方会 grep `binary64.h` 确认无浮点运算。

---

## Task 2：行/列定点化（CPU）

**文件：** `src/arithmetic/quantize/quantize.h`、`tests/integer_oracle/golden/quantize.txt`、`tests/integer_oracle/test_quantize.cpp`。

**接口：**

```cpp
struct VecStats { int32_t emax; int32_t lsb_min; bool all_zero; };   // L2 的两个极值
RESIDUUM_HD void    stats_accumulate(VecStats& s, uint64_t bits);    // 可结合、可交换（供 GPU 归约）
RESIDUUM_HD VecStats stats_merge(VecStats a, VecStats b);
RESIDUUM_HD int32_t scale_exponent(VecStats s, int q, bool* exact);  // L2 的 a
// RN_even(value(bits) * 2^-a) 写成 little-endian limbs（|X| <= 2^q，q <= 127），返回符号
RESIDUUM_HD bool    quantize_one(uint64_t bits, int32_t a, uint32_t* limbs, int nlimbs);
```

**行为约定：** L2。`q` 的合法范围 [1, 127]（依据：s=24 时 P 为 184 bits，L3 给出的单侧位数不超过 92）。`stats_merge` 满足结合律与交换律（GPU 上要做并行归约）。输入含 Inf/NaN 时由调用方先分类，本函数对其行为未定义但不得越界写。

**必测：**
- [ ] golden（`residuum_ref.quantize.quantize_vector`，≥ 300 行向量 × 17 元素，q ∈ [2,60]，元素指数跨度 ±60）：`a`、`exact`、每个整数逐位一致。
- [ ] `[3.0, -5.0, 0.0, 8.0]`，q=55 → 整数 `[3,-5,0,8]`，a=0，exact=true（不无谓放大）。
- [ ] subnormal 行 bits `[0x1, 0x5, 0x8000000000000007]`，q=50 → `[1,5,-7]`，a=-1074，exact=true。
- [ ] 全零行（含 -0.0）→ a=0，全 0，exact=true。
- [ ] Review Focus 1：构造一行使最大元素舍入后恰为 $2^q$：q=4，行 `[15.5, 1.0]` → emax=3，lsb_min=-1，a=max(0,-1)=0，X=`[16, 1]`（15.5 平局取偶到 16=2^4），exact=false。
- [ ] 性质测试：对每个随机用例用 GMP 有理数核对 $|X2^a-x|\le2^{a-1}$，exact 行误差为 0。
- [ ] `stats_merge`：随机切分同一向量为 2/3/7 段，任意顺序合并，结果与顺序累积相同。

**验收：** E1(a)。

---

## Task 3：Basis、residue、宽整数、CRT-E / CRT-G（CPU）

**文件：** `src/arithmetic/rns/{basis.h,residue.h}`、`src/arithmetic/crt/{wide_uint.h,crt_e.h,crt_g.h}`、`tests/integer_oracle/golden/{crt_s16.txt,residue.txt}`、`tests/integer_oracle/test_rns_crt.cpp`。

**接口：**

```cpp
// basis.h：对 generated/basis_tables.h 的只读视图
const basis::Table* find_basis(int s);                 // 不存在返回 nullptr

// residue.h
RESIDUUM_HD int8_t   residue_centered(const uint32_t* limbs, int nlimbs, bool neg, uint32_t p);  // L5
RESIDUUM_HD uint32_t reduce_acc(int32_t acc, uint32_t p);       // 任意 int32 -> canonical [0,p)
RESIDUUM_HD uint32_t addmod(uint32_t a, uint32_t b, uint32_t p);

// wide_uint.h：定长 little-endian uint32 limbs
template <int N> struct WideUint { uint32_t limb[N]; };
template <int N> RESIDUUM_HD void mul_add_small(WideUint<N>& acc, const uint32_t* w, uint32_t r);  // acc += w * r, r < 256
template <int N> RESIDUUM_HD bool mod_center(WideUint<N>& s, const uint32_t* P, uint32_t sum_pm1); // L7：s <- |centered(s mod P)|，返回 neg

// crt_g.h：Garner，作为独立实现（与 crt_e 不共用代码路径）
bool crt_g(const basis::Table& t, const uint32_t* residues, uint32_t* out_limbs /* |z| */);
```

**行为约定：**
- L5–L7。`reduce_acc` 对全部 2^32 个 int32 输入中的任意值都返回正确的 canonical residue（负数要对）。
- `mod_center` 的 `sum_pm1` = $\sum(p_l-1)$：$S<P\cdot\texttt{sum\_pm1}$，实现可用"估商 + 修正"或逐次减，方案自选，但必须在函数头注释里写出中间量不溢出 N 个 limb 的证明（§4.5"若做逐项模 P 约减则须证明 carry/中间乘积范围"）。
- `WideUint` 的 N 取 `Table::crt_e_limbs`；s=16 时 N=5。
- 生成的 `basis_tables.h` 是验收方资产；需要新增常数（如约减用的 magic number）时，施工方向验收方提需求，由 `generate_basis.py` 加字段并加 verify，不手写进源码。

**必测：**
- [ ] `find_basis(s)`，s=2..24：与对应 JSON 的 moduli、P、weights、safe_k 逐项一致；`find_basis(1)`、`find_basis(25)` → nullptr。
- [ ] `reduce_acc`：对每个模数，输入 `{INT32_MIN, INT32_MIN+1, -p, -1, 0, 1, p-1, p, INT32_MAX}` 及 1e6 个随机 int32 → 等于数学上的 `((acc % p) + p) % p`。
- [ ] `residue_centered`：golden（随机 1–128 bit 带符号整数 × 16 个模数）逐位一致；结果恒在 $[-(p-1)/2,(p-1)/2]$。
- [ ] CRT 往返（s ∈ {2,5,12,16,20,24}）：$z\in\{0,\pm1,\pm\text{half},\pm(\text{half}-1),\pm(2^{32}-1),\pm2^{32},\pm(2^{64}-1),\pm2^{64}\}$（落在范围内者）及每个 s 3000 个 $[-\text{half},\text{half}]$ 随机数 → `crt_e` == `crt_g` == z。
- [ ] 最坏和：全部 residue = $p_l-1$ → `mul_add_small` 累加后无 limb 溢出（与 GMP 求和逐 limb 一致）。
- [ ] 故障注入：正确 residue 向量改坏任意一个分量 → `crt_e` 结果 ≠ 原值。
- [ ] GMP 交叉：上述全部 CRT 用例同时用 `mpz` 直接算 $\sum r_lw_l \bmod P$ 对照。

**验收：** E1(a)；`mod_center` 的范围证明写在注释里且验收方能逐行核对。

---

## Task 4：位数预算、认证、CPU 参考 GEMM、MPFR/GMP oracle、生成器

**文件：** `src/arithmetic/bounds/{plan_bits.h,certify.h}`、`src/arithmetic/reference/gemm_ref.{h,cpp}`、`tests/mpfr_oracle/{exact_gemm.h,exact_gemm.cpp}`、`tests/integer_oracle/test_gemm_ref.cpp`、`tests/common/generators.{h,cpp}`、`tests/integer_oracle/golden/gemm_cases/`。

**接口：**

```cpp
struct BitBudget { int qa, qb; bool ok; };
BitBudget plan_bits(const basis::Table& t, int64_t K);                         // L3

struct Certificate {
  bool unique_crt;            // L4，宽整数核对
  int  u_bits, v_bits;        // bitlen(U), bitlen(V)
  int  chunk[basis::kMaxModuli];   // L6：每模实际 chunk
};
Certificate certify(const basis::Table& t, int64_t K, const uint32_t* U, const uint32_t* V, int nlimbs, int k_align);

enum class RefStatus { Ok, NonFinite, PlanRejected };
// column-major，alpha=1，beta=0；out_bits 为 binary64 位模式。可选输出 a/b 指数与 exact 标志供测试用。
RefStatus gemm_ref(const basis::Table& t, int64_t m, int64_t n, int64_t k,
                   const double* A, int64_t lda, const double* B, int64_t ldb,
                   uint64_t* C_bits, int64_t ldc, RefDebug* dbg = nullptr);

// tests/mpfr_oracle：GMP 精确 dyadic 点积后单次 RNE（§7.1 的 C*）
void exact_gemm(int64_t m, int64_t n, int64_t k, const double* A, int64_t lda,
                const double* B, int64_t ldb, uint64_t* C_bits, int64_t ldc);
```

**行为约定：**
- `gemm_ref` 的每一步按 L1–L9，并在内部做"INT32 accumulator 越界即 abort"的检查（对应 `residuum_ref.rns.modular_gemm` 的 `OverflowError`）。它是 GPU 各阶段的逐位对照对象，要能输出中间量：定点整数、每模 residue 平面、每模 GEMM 的 canonical 结果、CRT 整数、a/b（通过 `RefDebug`）。
- `exact_gemm` 用 GMP `mpz` 做精确 dyadic 求和再 RNE，不用固定精度 MPFR 近似（§7.1"MPFR 不是设置 128 bits 就自动得到 exact truth"）。另提供一个 MPFR 版本，精度按 $2\times53+\lceil\log_2K\rceil+(\text{输入指数跨度})$ 自动取，对 tie/极端指数用例与 GMP 版本逐位互核。
- 生成器（C++，供 GPU 测试直接用；公式与 `residuum_ref/gen.py` 相同，seed 显式）：uniform[-1,1)、hpl_like、phi(φ) = `(rand-0.5)*exp(φ*randn)`、row_col_scaled、cancellation、sparse、normal、rank-deficient、以及 §7.2 的定向构造（exact ties、signed zero、min normal、subnormal、near overflow）。C++ 与 Python 的随机数流不要求相同；跨语言对照一律通过 golden 文件里的具体矩阵（十六进制位模式），不通过"相同 seed"。
- phi 公式来自 Ozaki-II 论文；"对齐 GEMMul8 的具体版本"（§7.2）放到 Task 8 克隆 GEMMul8 之后核对，核对结果写进 `docs/PROVENANCE.md`。

**必测：**
- [ ] `plan_bits`：s=16、K=64 → (58,59)；`Basis([3,5])` 等价的小表、K=16 → `ok=false`。K ∈ {1, 2^10, 2^14, 2^20} 的期望值由 `residuum_ref.gemm.plan_bits` 给出并写入 golden。
- [ ] golden 矩阵集（`dump_golden.py` 导出，每个不大于 16×64×16）：uniform、hpl、phi ∈ {0.5,1,2,3,4}、rowscaled、cancel、sparse、normal、rankdef、subnormal（`ldexp(uniform,-1040)`）、nearoverflow（2^600 与 2^420 量级）、zeros（一整行 0、一整列 -0.0）。每个用例核对：定点整数、a/b、每模 canonical residue、CRT 整数 Z、输出 bits，全部与 golden 逐位一致。
- [ ] 上述每个用例：`Z == X@Y`（GMP）；L10 的界成立（GMP 有理数）；输出 bits == `pack_rne(Z, a+b)`。
- [ ] 无量化误差情形：$A=\text{randint}(\pm2^{20})\cdot2^{-7}$（11×50），$B=\text{randint}(\pm2^{20})\cdot2^{9}$（50×6）→ 所有行列 exact，`gemm_ref` 输出 == `exact_gemm` 逐位相同。
- [ ] uniform 16×64×16，s=16 → 对 `exact_gemm` 的最大 ULP 距离 ≤ 1（验收方参考实测为 ≤ 1；依据：58/59 位定点的量化误差远小于半 ULP，只可能在舍入边界翻转一位）。
- [ ] 大 K 跨 chunk：A = 1×140000 全 127.0，B = 140000×2，一列全 127.0 一列全 -127.0 → Z = `[127²·140000, -127²·140000]`，输出与 `exact_gemm` 逐位相同（140000 > 最小 safe_k 133144）。
- [ ] P 不足：s=2 的表 + 强制 qa=qb=20 → `PlanRejected`；同一输入用 `plan_bits` 自动位数 → `Ok`。
- [ ] 非有限：B 的一个元素换成 NaN / +Inf / -Inf → `NonFinite`，`C_bits` 未被写（预填 canary 后检查）。
- [ ] `lda > m`、`ldb > k`、`ldc > m`：padding 行填 NaN，结果不受影响，`C` 的 padding 行 canary 不变。
- [ ] GMP 版与 MPFR 版 `exact_gemm` 在全部 golden 用例上逐位一致。

**验收：** E1(a)(b)。**这是 Gate G0 的主体**："所有 exact CRT/rounding oracle 一致；越界拒绝、量化 error bound 成立"。

---

## Task 5：G0 验收包

**文件：** `experiments/<日期>_g0/{run.log, summary.md}`。

- [ ] 在 181 上从干净构建目录跑 `ctest --preset cpu-181 -L unit` 与 `python3 -m unittest discover -s tests/integer_oracle`，完整输出进 `run.log`。
- [ ] `summary.md`：逐条列出 Task 1–4 的必测项 → 通过/未通过 + 对应测试名；列出两套独立 oracle（Python 大整数、GMP/MPFR）各覆盖了哪些量。
- [ ] `compile-only-sm89-sm86` preset 下，算术层头文件作为 device 代码能被 `nvcc -arch=sm_89`、`sm_86`、`sm_120` 编译（只编译一个调用了全部 `RESIDUUM_HD` 函数的空 kernel；此项需要 nvcc，在 181 用 `/opt/cuda/bin/nvcc` 做）。

**Gate G0 判据：** Task 1–4 全部必测项通过；无任何"跳过"的测试；验收方抽查 golden 生成脚本确能由 `residuum_ref` 复现同一文件。

---

## Task 6：设备能力探测与 fingerprint（需要 D3）

**文件：** `src/kernels/common/device_caps.{h,cu}`、`tools/fingerprint/fingerprint.{cu,py}`、`experiments/<日期>_fingerprint_fulda/fingerprint.json`。

**接口：**

```cpp
struct DeviceCaps {
  int sm_major, sm_minor;
  int num_sms, max_threads_per_block, max_regs_per_sm_proxy;   // 后者来自 cudaDevAttr，可用则填，不可用填 -1
  size_t smem_per_block_default, smem_per_block_optin, smem_per_sm;
  size_t total_mem, free_mem;
  bool mma_s8_m16n8k32;       // 由"编译成功 + 运行一个已知答案的 16×8×32 乘法"共同确认
};
int query_device_caps(int device, DeviceCaps* out);
```

**行为约定：**
- 字段全部来自 `cudaDeviceGetAttribute` / `cudaMemGetInfo` 或实际运行探针，不写死任何来自文档的数字（D1、§2"均由设备属性和实测决定"）。
- `mma_s8_m16n8k32` 探针：用 §5.2 的 PTX 指令串（不带 `.satfinite`）乘两个已知 int8 小矩阵，结果与 CPU 整数乘法逐位比较。若 SM120 上该指令不可编译或结果不符，**停下报告**，不得自行换成别的 atom 继续（这会改变整个 M1 的内核骨架，属于要用户拍板的事）。
- fingerprint JSON 字段（§11）：GPU 名称 / SM / VRAM / PCIe link（宽度与代际）/ driver / toolkit / cuBLAS 版本 / CUTLASS commit（没锁时写 null）/ 编译器与 flags / git SHA（没有仓库时写 null）/ 功耗上限与当前温度 / ECC（不可用写 null）。每个实验目录都要拷一份。

**必测：**
- [ ] fulda 上运行 fingerprint → JSON 中 GPU 名称含 "5090"、SM = 12.0、driver = 615.71.09（与 `nvidia-smi` 输出一致）。
- [ ] MMA 探针：16×8×32，A 全 127、B 全 127 → 每个元素 = 127·127·32 = 516128；A 全 -128、B 全 -128 → 524288；随机 int8 → 与 CPU 一致。
- [ ] `compute-sanitizer` 跑探针无报错。

**验收：** JSON 与 `nvidia-smi` 原始输出并排贴出；探针三个用例的期望值与实际值。

---

## Task 7：Roofline 微基准（需要 D3、D4）

**文件：** `benchmarks/micro/{mma_int8,fp64_fma,fp32_fma,mulhi,limb_add,mem_bw,smem_bw}.cu`、`benchmarks/micro/run_micro.sh`、`experiments/<日期>_roofline_fulda/`。

**测什么（§2、§11）：** 每项一个独立可执行，输出一行 CSV：

| 项 | 定义 | 单位 |
|---|---|---|
| `mma_int8` | 纯寄存器内 `m16n8k32` s8 MMA 循环，无内存访问，dense 输入 | TOPS（1 MAC = 2 ops，§2） |
| `fp64_fma` / `fp32_fma` | 纯寄存器 FMA 循环 | TFLOP/s |
| `mulhi` | `__umulhi` 32-bit 循环 | 1e9 op/s |
| `limb_add` | 5-limb `add.cc/addc` 链（Task 3 的 `mul_add_small` 形状） | 1e9 链/s |
| `mem_bw` | 全局内存顺序读 / 顺序写 / 读写 | GB/s |
| `smem_bw` | 单 CTA shared memory 读写 | GB/s |
| INT4、FP8 | 仅当 Task 6 风格的探针确认可用时才测；否则 CSV 写 `unavailable` | — |

**行为约定：** 每项跑到时钟/温度稳定后取样（稳定的定义、重复次数由施工方实测抖动后写进 `bench_protocol.md`，E2）；同时记录运行前后的温度与功耗。结果只叫"本机实测 roofline"，任何文档不得把它写成架构常数。

**必测 / 交付：**
- [ ] `results.csv`：每项 median/p10/p90。
- [ ] 理论上限表：$I_8/s$（s=16 及 s∈{12,14,18,20}）effective TFLOP/s，标注"不含编码/约减/CRT，不是实测"（§11）。
- [ ] `ncu` 对 `mma_int8` 的一份报告存档（MMA 管线利用率、寄存器数），作为后续内核的参照。

**验收：** 这是测量任务，没有通过阈值；验收看：方法是否符合 E2、是否如实报告 unavailable、数字是否带 fingerprint。

---

## Task 8：对抗基线（需要 D3、D5、D8）

**文件：** `src/kernels/native/cublas_native.{h,cu}`、`benchmarks/baselines/{cublas_native,cublas_emu,gemmul8,cutlass_int8}/`、`docs/bench_protocol.md`、`experiments/<日期>_baselines_fulda/`。

**接口：**

```cpp
// Path C 与基线共用：专用 handle，显式关闭定点模拟（§6.1）
struct NativeBlas;                                   // opaque
int native_create(NativeBlas** h, int device);
int native_dgemm(NativeBlas* h, cudaStream_t s, /* 标准 dgemm 参数，device 指针 */ ...);
int native_destroy(NativeBlas* h);
```

**行为约定：**
- `cublas_native`：handle 的模拟策略显式设为关闭；`cublas_emu`：显式开启，并把 cuBLAS **实际选路**（是否真的走了模拟、mantissa 位数等 13.4.2 提供的可观察量）记进 CSV（§12 M0"记录实际模拟选路"）。具体 API 名以 fulda 上 `/usr/local/cuda-13.4/include/cublas_api.h` 与 13.4.2 文档为准，施工方查到后把所用符号与出处写进 `bench_protocol.md`；查不到选路观测手段就如实写"无法观测"。
- `gemmul8`：按其 README 构建，记录 commit、编译 flags、所用模数个数与 fast/accurate 模式（§1 表）。
- `cutlass_int8`：CUTLASS 自带的 INT8 GEMM（同 `m16n8k32` 形状），作为 G1 的"实测同形基线"。
- 所有基线统一用同一个 harness：同一输入生成器（Task 4）、同一计时方法、同一精度度量（Task 14 的 `metrics.py`，届时回填），输入输出均在设备上。
- 形状网格（M0 只要求方阵）：N ∈ {1024, 2048, 4096, 8192}；16384 的 native FP64 需要 3×2 GiB，可测则测，不可测写明原因。输入：uniform 与 phi ∈ {0.5, 2, 4}。

**必测 / 交付：**
- [ ] 每个基线在 N=1024 uniform 上的输出与 `exact_gemm` 抽样对照（固定 seed 抽 4096 个元素），报告最大 ULP 与 $e_{\rm elem}$——确认 harness 没接错，不是给基线定验收线。
- [ ] `results.csv`：基线 × 形状 × 输入分布的 effective TFLOP/s（median/p10/p90）、显存峰值、误差指标、cuBLAS 实际选路。
- [ ] `bench_protocol.md`：计时方法、warmup、重复次数及依据、独占 GPU 的确认方式、所用符号与版本。

**验收：** E2、E3（跑之前交计划表）。**M0 Exit**（§12）：G0 通过 + 可复现的基线性能/精度曲线。

---

# M1 — SM120 single-kernel proof

M1 支持域（写进 `docs/contracts.md`，Task 14）：`alpha=1, beta=0`；`ta=tb=N`；column-major；有限输入（含 subnormal）；s=16 固定 basis，位数按 L3；任意 M、N、K ≥ 1 且计划可被 L4 认证；输入输出为设备指针。域外一律返回"不支持"状态，M1 不做 fallback。

GPU 各阶段的中间表示（M1 锁定一个物理布局，§5.4）：

- 定点整数**不落地**：scan 得到每行/列的 `a`、`exact`；encode 直接从 binary64 位模式算出各模 residue。
- Encoded A：`int8`，布局 `[modulus l][k][i]`（即每模一个 M×K column-major 平面）；Encoded B：`[modulus l][j][k]`（每模一个 K×N column-major 平面）。是否改成 interleaved / packed tile 是 Task 13 的消融项，不是 M1 默认。
- 行列元数据：`int32 a[M]`、`int32 b[N]`、`uint8 exact_a[M]`、`uint8 exact_b[N]`，以及全局 `U`、`V`（各 ≤ 4 个 uint32 limb）。

## Task 9：GPU scan + encode

**文件：** `src/kernels/sm120/encode/{scan.cu, encode.cu, encode.h}`、`tests/gpu/test_encode.cu`。

**接口：**

```cpp
struct ScanResult {          // 全部在设备内存
  int32_t* exp;              // 长度 M（A 的行）或 N（B 的列）
  uint8_t* exact;
  uint32_t* umax;            // 全局 max |X|，4 limbs
  uint32_t* flags;           // bit0: 出现非有限值
};
// which: 0 = 按行归约（A），1 = 按列归约（B）
int scan_matrix(cudaStream_t s, int which, int64_t rows, int64_t cols,
                const double* X, int64_t ld, int q, ScanResult out);
int encode_matrix(cudaStream_t s, int which, const basis::Table& t, int64_t rows, int64_t cols,
                  const double* X, int64_t ld, const int32_t* exp, int8_t* planes /* s 个平面 */);
```

**行为约定：**
- scan 用 Task 2 的 `stats_accumulate/merge/scale_exponent`（E9），对 A 按行、对 B 按列归约；同一趟里检测非有限值并置 flag（不提前返回主机、不 `cudaDeviceSynchronize`；flag 的读取时机由 Task 14 的驱动决定）。`umax` 需要第二趟（知道 `a` 之后才能算 $|X|$）或与 encode 合并，方案自选，但结果必须等于 CPU 的 $U$。
- encode 对每个元素：`quantize_one` → 对 s 个模数 `residue_centered`。可以用任何等价的快速算法（例如按 limb 的 $2^{32k}\bmod p$ 表），但输出必须与 `gemm_ref` 的 residue 平面逐字节一致。
- 两个 kernel 都不得使用 FP64 算术指令处理数据（位模式按 `uint64_t` 读入）。
- workspace：encode 输出 $s(MK+KN)$ 字节由调用方分配（§5.4）；kernel 自身不分配。

**必测（与 `gemm_ref` 的 `RefDebug` 逐位对照）：**
- [ ] Task 4 全部 golden 矩阵：`exp`、`exact`、`umax`、s 个 residue 平面逐字节一致。
- [ ] 形状扫描：(M,K) ∈ {1,2,31,32,33,255,256,257} 的全部组合（uniform）→ 与 CPU 一致。
- [ ] `ld = rows + 3`，padding 填 NaN → 结果不变且 `flags` 不置位。
- [ ] 含 1 个 NaN / Inf 的 1024×1024 → `flags.bit0 = 1`。
- [ ] Review Focus 1、5、6、8 各一个定向矩阵。
- [ ] 2048×2048 phi=4：与 CPU 全量逐字节一致（CPU 侧耗时未测；若实测超过 E6 的 60 s 上限则改为 1024 并在测试注释写明实测时间）。
- [ ] `compute-sanitizer` 下跑 257×255 用例无越界。

**验收：** E1(a)。

---

## Task 10：单模 INT8 MMA GEMM + 精确分块约减（Gate G1）

**文件：** `src/kernels/sm120/int8_gemm/{modgemm.cu, modgemm.h}`、`tests/gpu/test_modgemm.cu`、`benchmarks/gemm/bench_modgemm.cu`。

**接口：**

```cpp
struct ModGemmConfig { int tile_m, tile_n, tile_k, stages, chunk; };   // chunk 按 L6，且为 tile_k 的倍数
// 输出 canonical residue：uint8，M×N column-major
int modgemm(cudaStream_t s, const ModGemmConfig& cfg, uint32_t p,
            int64_t m, int64_t n, int64_t k,
            const int8_t* Ap, const int8_t* Bp, uint8_t* Rp, int64_t ldr);
```

**行为约定：**
- 内核骨架：CuTe TiledMMA，atom = Task 6 确认可用的 `m16n8k32` s8；起步配置 64×32×64、128 线程、2 stages（§5.2）。
- K 方向：每 `chunk` 项把 INT32 accumulator 做 `reduce_acc` 后 `addmod` 进 residue accumulator，再归零（L6）。chunk 由调用方给出，kernel 内不得自行放大。
- 尾部：M、N 的尾 tile 用 predication（只屏蔽越界的 load/store，MMA 照常对零填充数据执行，Global Constraint 9）；K 的尾部零填充。
- 输出直接写 canonical `uint8`（这是 V0 所需；V1 不经过这个输出）。
- 不得使用 split-K（Global Constraint 10）。

**必测：**
- [ ] 与 `gemm_ref` 的每模 canonical 结果逐字节一致：Task 4 全部 golden × 16 个模数。
- [ ] 尾部形状：M,N ∈ {1, 31, 32, 33, 63, 64, 65, 129}，K ∈ {1, 31, 32, 33, 63, 64, 65, 1000} 的全部组合，随机 residue → 与 CPU 整数乘法（int64 累加后取模）一致。
- [ ] 极值同号：全 127 × 全 127、全 -127 × 全 127、p=255，K = chunk、chunk+1、2·chunk-1、2·chunk，其中 chunk 取 `safe_k` 向下对齐到 tile_k 的值（133120，对 tile_k=64）→ 结果 = `(±127²·K) mod 255`。
- [ ] 故意把 chunk 设为 `safe_k` 的 2 倍并喂极值同号输入 → 结果**必然错误**（证明测试确实能抓到 INT32 环绕；该用例标记为"预期不等"）。
- [ ] 输出 buffer 前后各放 4096 字节 canary，`ldr = m + 5` → canary 与 padding 不变。
- [ ] `compute-sanitizer` 跑 65×65×65 无报错。

**G1 测量（E2、E3）：**
- [ ] `bench_modgemm`：N ∈ {2048, 4096, 8192} 方阵单模 GEMM 的 INT8 TOPS，与 Task 8 的 `cutlass_int8` 同形状同机对比；另报告"去掉约减的纯 MMA 版本"以分离约减成本。
- [ ] `ncu` 报告：registers/thread、local memory spill（应为 0，非 0 则列出）、MMA 管线利用率、eligible warps、shared bank conflicts（§5.2）。`ptxas -v` 输出存档。
- [ ] tile 候选 32×32×64、64×32×64、64×64×64、128×64×64 各一行结果。

**Gate G1 判据（§11）：** 正确性必测全部通过（硬性）；性能"初始目标 ≥80% 实测同形基线，低于则记录原因"——低于 80% 不算验收失败，但必须交一份基于 ncu 的原因分析，并由用户决定是否继续优化后再进 Task 11。

---

## Task 11：V0 参考流水线（全局 residue → CRT-E kernel → pack）

**文件：** `src/kernels/sm120/crt_v0/{crt_pack.cu, crt_pack.h}`、`src/blas/gemm/dgemm_m1.{h,cu}`、`tests/gpu/test_v0.cu`。

**接口：**

```cpp
// residue 平面 [l][j][i]（uint8 canonical）→ binary64 位模式
int crt_pack(cudaStream_t s, const basis::Table& t, int64_t m, int64_t n,
             const uint8_t* R, const int32_t* a, const int32_t* b, double* C, int64_t ldc);

enum class M1Variant { V0, V1, V2 };
struct M1Plan { M1Variant variant; int s; ModGemmConfig cfg; int qa, qb; };
// M1 驱动：scan → 认证 → encode → 内核 → C。返回状态；非有限/不可认证时不写 C。
int dgemm_m1(cudaStream_t s, const M1Plan& plan, int64_t m, int64_t n, int64_t k,
             const double* A, int64_t lda, const double* B, int64_t ldb, double* C, int64_t ldc,
             M1Diag* diag /* 可为 null */);
```

**行为约定：**
- `crt_pack` 每个元素：`mul_add_small` × s → `mod_center` → `pack_rne(…, a[i]+b[j])`（L7–L9），全部来自 Task 1/3 的头文件。无 FP64 算术。
- `dgemm_m1` 的认证（L4）在 M1 里允许一次 host 同步读回 `U`、`V`、`flags`（M1 是固定计划的验证阶段；该同步的耗时要在 `M1Diag` 里单独计时，§6.2"单独测量 D2H 同步成本"）。认证失败或 `flags` 置位 → 返回对应状态，**C 一个字节都不写**。
- V0 的 workspace：$s(MK+KN)$（encoded）+ $sMN$（uint8 residue 平面；注意这已经比 §5.4 假设的 INT32 $C_p$ 小 4 倍，写进报告时按实际字节数算）。超出可用显存时返回 workspace 不足，不自行降级。
- `M1Diag`：各阶段（scan / sync / encode / modgemm×s / crt_pack）的 CUDA event 时间、workspace 字节数、qa/qb、U/V 位数、每模 chunk。

**必测：**
- [ ] Task 4 全部 golden：输出 bits 与 `gemm_ref` 逐位一致。
- [ ] 形状网格 (M,N,K) ∈ {1,33,64,129}³ uniform 与 phi=4：与 `gemm_ref` 逐位一致。
- [ ] 512×512×512 的 uniform / phi∈{0.5,1,2,3,4} / cancellation / rowscaled：与 `gemm_ref` 逐位一致。
- [ ] 非有限输入、强制 P 不足（s=2 的表 + 大 K）→ 返回错误状态，C（预填 canary）完全不变。
- [ ] `ldc = m + 7`：padding 不变。
- [ ] 大 K：1×140000×2 极值用例（同 Task 4）→ 逐位一致。
- [ ] subnormal 输出：A、B 取 `ldexp(uniform, -530)` → 输出含 subnormal，与 `gemm_ref` 逐位一致；near-overflow 用例输出含 Inf 的位置与 `gemm_ref` 相同。

**验收：** E1(a)。V0 是之后 V1/V2 的 GPU 侧逐位对照基准。

---

## Task 12：V1 融合内核（tile-local CRT-E + RNE pack）

**文件：** `src/kernels/sm120/crt_fused/{fused_v1.cu, fused_v1.h}`、`tests/gpu/test_v1.cu`。

**接口：** 通过 `dgemm_m1` 的 `M1Variant::V1` 进入；内核入口：

```cpp
struct FusedConfig { int tile_m, tile_n, tile_k, stages, modulus_group; int chunk[basis::kMaxModuli]; };
int fused_v1(cudaStream_t s, const FusedConfig& cfg, const basis::Table& t,
             int64_t m, int64_t n, int64_t k,
             const int8_t* Ap, const int8_t* Bp,          // Task 9 的 encoded 平面
             const int32_t* a, const int32_t* b, double* C, int64_t ldc);
```

**行为约定：**
- 循环顺序锁定为 §5.3：output tile → modulus → K chunks → MMA → `reduce_acc`/`addmod` → 该模完成后 `mul_add_small` 进 tile-local 宽整数 → 所有模完成后 `mod_center` + `pack_rne` → 直接写 `double`。
- **不存在全尺寸的每模结果平面**：除 `C` 以外，内核对全局内存只读（Gate G2 的硬性条件）。
- 起步配置：`modulus_group = 1`（模数串行）、tile 64×32×64 与 32×32×64（§12 M1"先 32×32/64×32 CTA"）、静态 tile 网格。宽整数状态放寄存器；s=16 时每个输出 5 limbs（"验收方资产"一节的实测事实）。
- spill 处理（Global Constraint 22）：`ptxas -v` 若报告 local memory spill，施工方依次尝试 smaller tile → 把宽整数状态放 SMEM → 分组，并把每一步的 ncu 数据留档；不得为保留"全寄存器"而接受 spill 后的净性能下降而不报告。
- 尾部规则同 Task 10。输出只写有效元素。

**必测：**
- [ ] Task 11 的**全部**必测用例换成 V1 → 输出与 V0 逐位一致（等价于与 `gemm_ref` 一致）。
- [ ] 额外形状：M,N ∈ {1, 31, 33, 63, 65, 127, 129}，K ∈ {1, 63, 65, 1000}，两个 tile 配置各跑一遍 → 与 V0 逐位一致。
- [ ] 2048 方阵 uniform 与 phi=4：V1 与 V0 输出 `memcmp` 相同。
- [ ] canary + `compute-sanitizer`（129×127×65）。
- [ ] 确定性：同一输入连跑 10 次，输出 `memcmp` 全同（§7 `deterministic=true` 的最低要求）。

**G2 测量（E2、E3）：**
- [ ] `ncu`：global store 字节数 ≈ $8MN$（只有 C）；global load 字节数；registers/thread；local memory spill；MMA 利用率；eligible warps。
- [ ] N ∈ {2048, 4096, 8192} 方阵（8192 需要 encoded workspace 约 2 GiB，§5.4）：V0 与 V1 的 `M1Diag` 分阶段时间与端到端时间；uniform 与 phi=4。

**Gate G2 判据（§11）：** "profiler 证明无全尺寸 C_p 写出、无显著 spill；V1 对 V0 在若干大 shape 有净收益"。本计划的具体化：(i) ncu 的 global store 只有 C（硬性）；(ii) spill 字节数如实报告，非零时附处理过程；(iii) 在 {4096, 8192} 中至少一个形状上，V1 端到端按 E2 的写法快于 V0。(iii) 不成立 → 不算施工失败，交数据由用户决定走 §14 的哪条降级路线。

---

## Task 13：消融矩阵（按测量选默认）

**文件：** `benchmarks/gemm/ablation_m1.{cu,sh}`、`experiments/<日期>_m1_ablation/`、`docs/adr/0003-m1-default-kernel.md`。

每个变体都必须先通过"与 V0 逐位一致"（512 方阵 uniform + phi=4 + Task 4 golden）才有资格进性能表。

| 维度 | 取值（§12 M1） | 备注 |
|---|---|---|
| CTA 调度 | static 网格 / persistent grid-stride | persistent 只是候选（§5.3） |
| modulus_group | 1 / 2 / 4 | 组内并行占更多 accumulator 寄存器 |
| CRT | CRT-E / CRT-G（GPU 版 Garner） | CRT-G 的 GPU 实现放 `crt_fused/` 内，逐位对照 CPU `crt_g` |
| 宽整数状态 | 寄存器 / SMEM | |
| tile | 32×32、64×32、64×64、128×64（×64） | 128×64 在 128 线程下无法全寄存器（§5.2 表） |
| encoded 布局 | modulus-major / interleaved group | §5.4 |
| limb 实现 | 可移植 C++（E9）/ PTX `add.cc`·`addc` / uint16 limbs | §4.5 |

**不做全因子**：先各维度单独对起步配置做单因素比较，再对每维前两名做组合；组合数与预计机时在跑之前交计划表（E3）。

**交付：** `results.csv`（每行：配置、形状、端到端 median/p10/p90、ncu 关键量、是否与 V0 逐位一致）；ADR-0003 写明选哪个为 M1 默认以及数据依据；没分出胜负的维度保留起步配置并写"未分出胜负"。

**V2（原始 FP64 tile 按需编码，§5.1）** 作为本 Task 的最后一个实验：单独实现 `fused_v2`（CTA 内读 binary64 tile → 用 `a`/`b` 现场 quantize + residue → 其余同 V1），必须与 V0 逐位一致，然后只在 {2048, 4096} 上与 V1 比端到端时间与 workspace。V2 更慢不算失败（§5.1 已预期），照实记录。

---

## Task 14：M1 验证套件、指标工具、契约文档

**文件：** `tools/report/metrics.py`、`tests/gpu/test_m1_contract.cu`、`benchmarks/gemm/validate_m1.{cu,sh}`、`docs/contracts.md`。

**`metrics.py`（§7.1，输入：$\widehat C$ 与 $C^*$ 的位模式、S=|A||B|）输出：** $e_{\rm elem}$、$e_{\rm norm}$、ULP median/p99/max、普通相对误差（仅非零参考）、最大绝对误差、zero-denominator 个数及其绝对误差、非有限值分类计数。S 与 $C^*$ 由 `exact_gemm` 风格的精确计算给出（小矩阵全量；大矩阵对固定 seed 抽样的 (i,j) 做精确点积，并在报告里写明"仅验证样本"，§7.2）。

**验证网格：**

| 层 | 形状 | 输入 | 对照 | 判据 |
|---|---|---|---|---|
| 全量逐位 | (M,N,K) 取 {1,…,130} 中的定向集合（Task 11/12 已列） | 全部生成器 + 定向特殊值 | `gemm_ref` | 逐位一致 |
| 全量认证界 | ≤ 256×256×256 | 全部生成器 | `exact_gemm` + L10（GMP 有理数） | $|\widehat C-AB|\le\text{bound}+\frac12\text{ulp}$ 逐元素成立 |
| 抽样认证界 | 方阵 1024–8192；skinny K ∈ {16,32,64,128,256,512} × M=N=4096；矩形 (8192,1024,4096)、(1024,8192,4096) | uniform、hpl、phi∈{0.5,1,2,3,4}、cancellation、rowscaled、sparse | 抽 4096 个 (i,j) 的精确点积 | 同上（仅样本） |
| V0≡V1 | 上一行全部形状 | 同上 | `memcmp` | 全同 |
| 指标报告 | 上两行 | 同上 | — | 只报告，不设阈值；另列 `FAST_FP64` 的 $e_{\rm elem}\le10^{-14}$ 是否满足（§7 表） |

**`contracts.md`（M1 版）：** 支持域、L1–L10、返回状态表、"量化误差可非零、CRT 误差为零、输出一次 RNE"的三段式误差说明（§4.4）、确定性声明的适用范围（同版本、同架构、同 plan，§7）。

**验收：** 上表每行的日志；任何一个元素违反认证界即整体不通过（Global Constraint 15）。

---

## Task 15：M1 性能曲线与 G1/G2/G3 验收包

**文件：** `benchmarks/gemm/bench_m1.{cu,sh}`、`experiments/<日期>_m1_gates/{results.csv, summary.md, ncu/}`。

- [ ] 同精度性能曲线（E2、E3，独占 fulda）：N ∈ {1024, 2048, 4096, 8192} 方阵 + Task 14 的 skinny/矩形形状；输入 uniform 与 phi ∈ {0.5, 2, 4}；对象：RESIDUUM V0、V1（ADR-0003 的默认配置）、cuBLAS native FP64、cuBLAS emulation、GEMMul8（Task 8）。每个点：端到端 effective TFLOP/s、分阶段时间、显存峰值、误差指标（同一 `metrics.py`）、实际计划。
- [ ] "同精度"的含义写清楚：每个对象列出其 $e_{\rm elem}$ 与 ULP max；精度明显不同的点不得放在同一条性能对比结论里（§11 G3"同精度对比"）。
- [ ] `summary.md`：G1/G2/G3（M1 支持域）逐条给出证据位置；与 Task 7 的 $I_8/s$ 上限并排，给出"编码 + 约减 + CRT 的实际损失"（§1 表对 CUTLASS 的那一行）。
- [ ] 没达到的门禁写"未达到 + 数据 + 候选原因"，不改门禁、不挑有利形状。

**M1 Exit（§12）：** G1/G2/G3 对 M1 支持域通过。**决策点 D-M1（用户）：** 看 `summary.md` 决定 (a) 进 M2；(b) 先按 §14 的降级路线调整内核；(c) 把定位收缩到 §11 末段列的 niche。施工方在此停下等用户。
