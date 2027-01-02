# RESIDUUM 施工计划稿 v0.1 — B 册：M2–M6

> 总则（必读、决策项 D、Global Constraints、工程约定 E1–E10、锁定的数学定义 L1–L10、验收方资产）在 A 册：`docs/plans/2026-12-16-residuum-construction-plan-A-m0-m1.md`，B 册全部适用。
> **本册在 D-M1（A 册 Task 15 末尾的用户决策点）之后才开工。** M1 的实测可能改变内核骨架，本册 Task 16 起的内核相关条目届时由验收方按 ADR-0003 复核一次再发给施工方；接口、语义、测试用例部分不受影响。
> **2026-12-16 范围扩展：** 用户要求所有计算单元都作为 FP64 加速后端，见 [ADR-0006](../adr/0006-scope-fp64-acceleration-all-units.md) 与 [C 册](2026-12-16-residuum-construction-plan-C-fp64-backends.md)。GC13 与 B 册 Task 18/20 按 C 册调整。

---

## 未确认项（设计稿没写死、本册给了默认；用户可改）

| 编号 | 问题 | 本册默认 | 影响 |
|---|---|---|---|
| U1 | `NATIVE_COMPAT` 的"预定义 FP64 forward error bound"具体怎么判（§7 只说可用 $\gamma_K$ 作为一部分） | 理想判据是逐元素 $\text{bound}_{ij}\le\gamma_KS_{ij}$（$S=|A||B|$），但 $S_{ij}$ 的下界无法只从行列统计得到（先验算 $S$ 等于再做一次 GEMM）。M2 第一版因此用**充分条件**："所有行、列均 exact（量化误差为 0）"才判定满足，此时输出是精确乘积的一次 RNE，强于 $\gamma_K$ 界；否则 `NATIVE_COMPAT` 走 Path C。见 Task 18 | 决定 `NATIVE_COMPAT` 下模拟路径的命中率；命中率本身要在 Task 23 报告，命中率低是需要用户看的结论 |
| U2 | `FAST_FP64` 的"normalized tolerance 1e-14"以什么归一（§7、§7.1） | §7.1 的 $e_{\rm elem}$ 以 $S_{ij}$ 归一，但 $S$ 无法先验得到，故认证口径取**行列范数代理**：$\text{bound}_{ij}\le10^{-14}\cdot\|A_{i,:}\|_\infty\|B_{:,j}\|_\infty$；事后用 `metrics.py` 报告真实 $e_{\rm elem}$ | 代理不等于 $S_{ij}$；文档必须写明认证的是代理口径（§7"不承诺接近零的普通 relative error"） |
| U3 | `BOUNDED` 的 atol/rtol 合成方式 | 逐元素 $\text{bound}_{ij}\le\texttt{atol}+\texttt{rtol}\cdot\|A_{i,:}\|_1\|B_{:,j}\|_\infty$（右端可由行列统计精确算上界） | 同上 |
| U4 | alpha/beta 生产路径用哪种 epilogue（§4.4 两种） | `rounded product + native FP64 epilogue`（§14："生产版 native epilogue 优先"） | Task 17 |
| U5 | Path B（定点切片）做不做、何时做 | M2 只做可行性实验（Task 20），是否进主线由数据 + 用户定 | Task 20 |

U1–U3 涉及"认证口径"这种会写进对外契约的东西，**Task 18 开工前要用户过目一次**；其余按默认走。

---

## 文件结构（B 册新增）

```text
include/residuum/{blas.h, contract.h, runtime.h}        Task 21
src/blas/gemm/{dgemm.cu, epilogue.cu, staging.cu}       Task 16, 17
src/blas/batched/                                       Task 22
src/dispatcher/{features, planner, cost_model}/         Task 18, 19
src/kernels/splitting/                                  Task 20（实验）
src/runtime/{workspace, streams, prepared, diagnostics}/ Task 19, 21, 22, 25
src/interpose/{cublas, cblas, fortran}/                 Task 24, 25
src/blas/{rankk, trsm}/                                 Task 28, 29
src/blas/gemm/zgemm.cu                                  Task 27
src/solver/{cholesky, lu, refinement}/                  Task 31–33
tests/{contract_suite, abi, integration}/               Task 18, 21, 23, 24
benchmarks/{gemm, solver, application}/                 Task 23, 30, 33
```

---

# M2 — Production DGEMM & adaptive dispatcher

## Task 16：通用形状 —— trans、leading dimension、矩形、尾部

**文件：** `src/blas/gemm/dgemm.cu`、`src/kernels/sm120/encode/`（扩展）、`tests/gpu/test_dgemm_shapes.cu`。

**行为约定：**
- 支持 `ta, tb ∈ {N, T}`（实数 DGEMM 的 `C` 等同 `T`）。实现方式锁定为"**在 encode 阶段吸收转置**"：`op(A)` 为 M×K 的逻辑矩阵，scan 对 `op(A)` 的行归约、encode 直接产出与 M1 相同物理布局的 encoded 平面。融合内核不感知 trans（§5.4"首版只实现一个物理布局"）。
- row-major 不进内核：`Layout` 只在 Task 21 的 API 层通过"交换 A/B 与 trans"的恒等变换适配。
- 64-bit 形状：`m,n,k,lda,ldb,ldc` 全为 `int64_t`；内部索引不得用 32-bit 乘法。
- 退化形状（§9.1）：`m==0 || n==0` → 立即成功返回，不触碰任何指针；`k==0` → 按 `beta` 语义处理（见 Task 17），不访问 A/B。
- 参数检查：`lda < max(1, rows(A))` 等 → 返回 `RESIDUUM_STATUS_INVALID_VALUE` 并在 status 里带参数序号（与参考 BLAS 的 `xerbla` 参数位置对应）。

**必测：**
- [ ] 四种 (ta,tb) × 形状 (M,N,K) ∈ {1, 33, 64, 129}³ × uniform/phi=4：与 CPU 参考逐位一致。CPU 参考 = 先在 host 上显式构造 `op(A)`、`op(B)` 再调 `gemm_ref`。
- [ ] `lda,ldb,ldc` 各 = 最小值、最小值+1、最小值+17；padding 填 NaN / canary → 结果不变、padding 不变。
- [ ] 非对齐指针：A、B、C 的设备指针各偏移 8 字节（`double` 对齐但非 64 字节对齐）→ 逐位一致。
- [ ] 退化：m=0、n=0、k=0（beta=0 → C 置 +0；见 Task 17）；传入 `nullptr` 的 A/B（k=0 时）不崩溃。
- [ ] 非法参数：lda 过小、负的 m → 返回 INVALID_VALUE，C 不变。
- [ ] 大形状索引（纯 host 单元测试，不分配显存）：对索引/偏移计算函数喂 `ld = 2^31+8`、`j = 3` 以及 `m = n = 46341`（`m·n > 2^31`）→ 偏移量与 `__int128` 计算一致。

**验收：** E1(a)。

---

## Task 17：alpha/beta epilogue 与 staging/commit

**文件：** `src/blas/gemm/{epilogue.cu, staging.cu}`、`tests/gpu/test_epilogue.cu`。

**锁定语义（U4；§4.4、§9.1、§9.2）：**

设 $T_{ij}=\texttt{pack\_rne}(Z_{ij},a_i+b_j)$（M1 的输出）。

| 情形 | 输出 | 是否读旧 C | 是否访问 A/B |
|---|---|---|---|
| alpha=1, beta=0 | $T$ | 否 | 是 |
| alpha≠0, beta=0 | `fl(alpha * T)` | 否 | 是 |
| alpha≠0, beta=1 | `fma(alpha, T, C)` | 是 | 是 |
| alpha≠0, beta 任意 | `fma(alpha, T, fl(beta * C))` | 是 | 是 |
| alpha=0, beta=0 | +0 | 否 | **否** |
| alpha=0, beta=1 | C 不变（不写） | 否 | 否 |
| alpha=0, beta 其他 | `fl(beta * C)` | 是 | 否 |

- `fl`/`fma` 为设备上的 binary64 RNE 运算（这是 §4.4 允许的"少量 FP64 指令"）。运算顺序如上表锁定，以便 `deterministic=true`。
- alpha 或 beta 为 NaN/Inf：按上表字面执行（NaN 传播），不做"乘零优化改变语义"之外的特殊处理（§9.1）；`alpha==0` 判定是与 `0.0` 的 `==` 比较（-0.0 也算零）。
- 误差预算（§7"alpha/beta 要单独合成误差预算"）：epilogue 在 L10 之外新增的误差项写进 `contracts.md`：$|\alpha|\cdot\frac12\mathrm{ulp}(T)$（来自 T 的 RNE）+ 一次 `fl(beta*C)` 的半 ULP + 一次 fma 的半 ULP。认证界相应扩展为
  $$|D_{ij}-(\alpha AB+\beta C)_{ij}|\le|\alpha|\,(\text{bound}_{ij}+\tfrac12\mathrm{ulp}(T_{ij}))+\tfrac12\mathrm{ulp}(\beta C_{ij})+\tfrac12\mathrm{ulp}(D_{ij}).$$
- **Staging/commit（§9.2）**：Path A 的失败只可能发生在 scan/认证阶段（非有限、L4 不成立、workspace 不足），这些都在写 C 之前。实现必须保证：认证通过之前不写 C；认证通过之后内核不会再失败。因此默认**不需要**额外的 staging buffer；只有"异步 GPU 侧验证"路径（Task 19 的 guarded kernel）在 `beta≠0` 时才需要 staging 或保存旧 C，届时由 Task 19 规定。
- alias：`C` 与 `A` 或 `B` 重叠属于未定义行为（与参考 BLAS 相同），文档写明；debug 构建下检测到区间重叠返回 INVALID_VALUE。

**必测：**
- [ ] 上表 7 行各至少 3 个形状（含尾部形状）：输出与 CPU 参考逐位一致。CPU 参考 = `gemm_ref` 得到 T 的 bits 后，用**同样顺序**的 host `std::fma`/乘法算出期望（host 与 device 的 binary64 fma/mul 都是正确舍入，逐位可比）。
- [ ] beta=0 时旧 C 填 NaN → 输出不含 NaN（证明没读旧 C）。
- [ ] alpha=0 时 A、B 传 `nullptr` → 成功。alpha=0、beta=1 时 C 的每个字节不变（用只读页或 canary 校验没有写操作）。
- [ ] alpha=-0.0 → 与 alpha=0 同路径。
- [ ] alpha=NaN、beta=Inf 等：与"按上表字面用 host 运算"的结果逐位一致（NaN 只比较"是 NaN"）。
- [ ] 扩展认证界：≤128³ 的全部生成器 × (alpha,beta) ∈ {(1,0),(-2.5,0),(1,1),(0.3,-1.7)}，GMP 有理数逐元素核对上式。
- [ ] 失败不提交：beta=0.5、输入含 NaN → 返回状态非 OK（或按 Task 19 fallback），无 fallback 配置下 C 逐字节不变。

**验收：** E1(a)(b)。

---

## Task 18：Contract、certify、planner（规则版）

> 开工前：U1–U3 需用户过目。

**文件：** `include/residuum/contract.h`（Task 21 定稿，本 Task 先内部用）、`src/dispatcher/{features/stats.cu, planner/planner.cpp, planner/certify.cpp}`、`tests/contract_suite/`。

**接口（§6 的三个 struct 落地；字段可加不可改名）：**

```cpp
enum class Scheme   { ModularCRT, FixedSlice, Native };
enum class Accuracy { NativeCompat, Bounded, FastFp64 };          // CORRECT_ROUND 为研究，不在 M2
enum class RejectReason { None, NonFinite, PBasisExhausted, ContractNotProvable,
                          Workspace, UnsupportedArch, SmallProblem };

struct ProblemStats {            // 全部来自 GPU scan（§6 "GPU exponent/range analysis"）
  /* 每行/列：a 或 b、exact、|·|_1 上界、|·|_inf；全局：U、V 位数、非有限 flag */
};
struct KernelPlan {              // 可序列化 POD（§3："KernelPlan 必须是可序列化数据"）
  Scheme scheme; int arch; int basis_s; int tile_m, tile_n, tile_k, stages, modulus_group;
  int qa, qb; int chunk[basis::kMaxModuli];
  int variant;                   // V0/V1/V2
  uint64_t workspace_bytes;
  RejectReason fallback_reason;  // scheme == Native 时说明原因
};

int  plan_select(const ProblemDesc&, const Contract&, const ProblemStats&, const DeviceCaps&, KernelPlan* out);
bool plan_certify(const KernelPlan&, const ProblemDesc&, const Contract&, const ProblemStats&);   // 纯函数，可在 CPU 单测
size_t plan_serialize(const KernelPlan&, void* buf, size_t cap);
int    plan_deserialize(const void* buf, size_t len, KernelPlan* out);    // 版本不匹配 → 错误
```

**行为约定：**
- **basis 选择（§6.3"先用保守上界确定足够的 basis"）**：给定 K 与契约，从小到大找最小的 s 使 (i) L3 给出的 (qA,qB) 能让契约可证，(ii) L4 成立。s 的搜索范围 = 已生成的表（2..24）。找不到 → `PBasisExhausted` → Native。
- **契约认证**：按 U1–U3 的默认口径；所有比较用宽整数或"保守 log2 界"（Global Constraint 4），在注释里写出每个不等式的保守方向（只能把不满足判成不满足，不能反过来）。
- **小问题规则**：`SmallProblem`（走 Native）的阈值不在本 Task 发明——第一版 planner 对"小"不设阈值，全部尝试 Path A；阈值由 Task 23 的实测交叉点数据给出后，以 autotune 数据文件（`tools/autotune/` 生成、带 fingerprint）的形式加载（§6.2"初期 rule-based + microbench 参数"）。没有数据文件时不启用该规则。
- **计划缓存（§6.2）**：key = `(arch, op, layout, dtype, shape bin, exponent bin, contract, workspace, version)`；缓存命中只跳过 `plan_select` 的搜索，**`plan_certify` 每次都对本次输入的 stats 重新执行**（Global Constraint 12）。
- `workspace_limit`：planner 先尝试 V1 全局预编码；超预算则选 panel-streaming（Task 19）；再超则 Native（§9.3"显存不足先缩小 panel/模数组，然后 fallback"）。

**必测（CPU 单测为主，`plan_*` 是纯函数）：**
- [ ] 序列化往返：随机 KernelPlan → serialize → deserialize 字段全等；改版本号 → deserialize 报错；截断 buffer → 报错不越界。
- [ ] basis 选择单调性：同一 stats 下，K 增大 → 选出的 s 不减；契约放宽 → s 不增。
- [ ] `plan_certify` 的保守性（性质测试）：对 ≤64³ 的全部生成器，凡 `plan_certify == true` 的计划，实际执行后用 GMP 有理数核对契约不等式成立（零反例）。反方向不要求。
- [ ] 定向：全整数小矩阵（所有行列 exact）→ `NativeCompat` 选 ModularCRT；phi=4 且 K 大到任何 s ≤ 24 都不可证 → Native + `PBasisExhausted`；含 NaN → Native + `NonFinite`。
- [ ] 缓存：同 key 两次调用，第二次输入把一行换成指数跨度极大的数据（使原计划不可证）→ 第二次不得沿用旧计划执行 Path A。
- [ ] `workspace_limit` = 1 MiB、4096 方阵 → 不选全局预编码。

**验收：** E1(b) + 上述性质测试零反例。

---

## Task 19：Runtime —— workspace、Path C fallback、GPU 侧验证、panel streaming、PreparedMatrix

**文件：** `src/runtime/{workspace/pool.cu, streams/, prepared/prepared.cu, diagnostics/diag.cu}`、`src/blas/gemm/dgemm.cu`（驱动）、`tests/gpu/test_runtime.cu`。

**行为约定：**

1. **Path C（§6.1）**：Task 8 的 `NativeBlas` 专用 handle（显式关闭模拟），绑定调用方的 stream。fallback 的触发点只有 planner 返回 Native 与认证失败两处，都在写 C 之前。每次调用的 `Diagnostics` 记录 `scheme`、`fallback_reason`。
2. **host 决策 vs GPU 侧验证（§6.2）**——两种执行模式，都要实现：
   - `SyncPlan`（默认）：scan 后读回 stats（一次 D2H 同步）→ host planner → 执行。同步耗时进 diagnostics。
   - `FixedPlan`（graph capture 与低延迟路径）：调用方通过 `prepare`/预计划给定 KernelPlan；运行时 GPU 侧执行 `plan_certify` 的设备版（同一份 `RESIDUUM_HD` 判定代码），结果写入 device flag；内核为 **guarded**：flag 为假时内核不写 C，并在同一 stream 上排入 Path C 的条件执行。由于 cuBLAS 调用无法由 device flag 条件化，`FixedPlan` 下的 fallback 实现方式锁定为：Path A 写入 staging buffer，随后一个 select kernel 按 flag 从 staging 或"无条件执行的 Path C 结果"中择一提交——**代价是失败时两条路径都执行**。这个代价要在文档里写明，且 `FixedPlan` 只在用户显式选择时启用。
3. **workspace pool（§9.3）**：每 handle 一个池；可选 `cudaMallocAsync`；`workspace_limit` 只约束本库（文档写明不限制进程总显存）；graph capture 期间只用预分配。并发：同一 handle 不保证线程安全（同 cuBLAS 约定，文档写明）；不同 handle 可并发；同一 handle 在不同 stream 上连续入队时，workspace 的复用必须由 event 保证前一次已完成，否则另分配。
4. **Panel streaming（§5.4"V1 必须另测小 workspace 的 panel streaming"）**：K 方向分 panel 编码，workspace = $s(M+N)\cdot K_{\rm panel}$；panel 之间的状态是**每模 residue accumulator**（canonical uint8，$sMN$ 字节）或 tile-local 宽整数无法跨 panel 保留——因此 streaming 模式锁定为"K-panel × V0 式 residue 平面累加 + 最后一次 CRT"，或"N/M 方向分块、每块内完整 V1"。两者都做，按 workspace 与实测选；后者不引入额外状态，作为默认。所有 panel 共用**同一组** a/b 与同一计划（先全矩阵 scan），否则不同 panel 的尺度不一致。
5. **PreparedMatrix（§5.4）**：`prepare(A, role)` 产出 opaque 对象：encoded 平面 + exp/exact/范数统计 + `{device, dtype, layout, ld, q, basis id, generation token, completion event}`。位数 q 在 prepare 时就固定，因此 prepared 操作数参与乘法时 L3 的预算分配变为"给定一侧 q，另一侧取剩余"；planner 要支持这一约束。失效规则：库无法得知用户改写了源矩阵——文档写明"源内容改变后必须重新 prepare"；提供 `residuum_prepared_validate`（重新 scan 并比对摘要统计）作为可选的 debug 检查，不作为正确性保证（Global Constraint 11）。
6. **diagnostics（§9.1）**：`get_plan_info` 返回 enqueue 时的计划（不同步）；`get_diagnostics` 返回 event 完成后的分阶段时间与 fallback 记录，调用它不触发全设备同步，只等待该次调用自己的 event。

**必测：**
- [ ] fallback 透明性：NaN 输入、P 不可证输入 → 输出与直接调用 `native_dgemm` **逐位相同**，`fallback_reason` 正确。
- [ ] `FixedPlan`：计划可证的输入 → 与 `SyncPlan` 输出逐位相同；计划不可证的输入（beta=0.5）→ 输出与 native 逐位相同、且旧 C 没被 Path A 的中间结果污染。
- [ ] workspace 耗尽注入（把池上限设为小于所需）→ 降级到 streaming 或 Native，输出正确，无泄漏（调用前后 `cudaMemGetInfo` 的 free 相同）。
- [ ] 并发 streams：两个 handle、两个 stream、两个 host 线程各跑 200 次不同形状 → 全部与参考逐位一致；`compute-sanitizer` 无竞争报告。
- [ ] 同一 handle 交替两个 stream 入队 50 次后统一同步 → 结果全部正确（验证 workspace 复用的 event 保护）。
- [ ] handle 生命周期：未完成的异步调用存在时 `destroy` → 先等待完成再释放，不崩溃。
- [ ] streaming 两种模式 × (1024×1024×4096, 4096×4096×1024)：与非 streaming 输出逐位相同。
- [ ] Prepared：`prepare(A)` 后与 3 个不同的 B 相乘 → 每次与非 prepared 路径在**相同 (qA,qB)** 下逐位相同（注意：prepared 路径的 q 分配可能不同于 L3 默认，所以对照对象是"强制同一 qA/qB 的 `gemm_ref`"）；prepared 对象用在错误 device / 错误 role → 返回错误。
- [ ] `get_plan_info` 在调用返回后立即可读且不阻塞（用一个故意很长的前序 kernel 占住 stream 来验证）。

**验收：** E1(a)。

---

## Task 20：Path B 可行性实验（定点切片，§6.1）—— 实验，不进主线

**文件：** `src/kernels/splitting/`（标记 experimental）、`experiments/<日期>_pathB/report.md`。

**范围：** 只回答一个问题——在 Path A 需要很大 s 或不可证的输入（宽指数、大 K）上，切片方案是否有可证且更快的区间。

**行为约定：**
- 数学规格先行：施工方先交一页 `docs/adr/0004-path-b-math.md`（切片宽度、每片乘积的精确域证明、片间累加的误差界，§6.1"需验证切片乘积的精确域及累加误差"），**验收方审过才写内核**。
- 复用 Task 10 的 INT8 MMA 内核做片乘积；累加与舍入在 CPU 参考里先实现并用 GMP 核对。
- 不接入 planner；通过实验可执行文件单独调用。

**交付：** 与 Path A、Native 在 phi ∈ {2,3,4}、K ∈ {4096, 16384, 65536} 上的同契约对比表（E2）；结论三选一：进主线（另开 Task）/ 保留实验 / 放弃，并给出数据依据。**决策点 D-PathB（用户）。**

---

## Task 21：Public C API / ABI

**文件：** `include/residuum/{blas.h, contract.h, runtime.h, version.h}`、`src/runtime/handle.cu`、`tests/abi/`。

**接口：** §9.1 的草案原样落地，加上：

```c
typedef enum { RESIDUUM_STATUS_SUCCESS = 0, RESIDUUM_STATUS_NOT_INITIALIZED, RESIDUUM_STATUS_INVALID_VALUE,
               RESIDUUM_STATUS_ALLOC_FAILED, RESIDUUM_STATUS_ARCH_MISMATCH, RESIDUUM_STATUS_EXECUTION_FAILED,
               RESIDUUM_STATUS_NOT_SUPPORTED, RESIDUUM_STATUS_CONTRACT_UNSATISFIABLE } residuum_status;

typedef struct { size_t struct_size;            /* 版本化：调用方填 sizeof */
                 int accuracy; double atol, rtol; int deterministic; int specials;
                 size_t workspace_limit; int allow_native_fallback; } residuum_contract;

typedef enum { RESIDUUM_POINTER_MODE_HOST = 0, RESIDUUM_POINTER_MODE_DEVICE = 1 } residuum_pointer_mode;
residuum_status residuum_set_pointer_mode(residuum_handle h, residuum_pointer_mode m);   /* alpha/beta */
residuum_status residuum_get_diagnostics(residuum_handle h, residuum_diagnostics* d);     /* 等待本次 event */
residuum_status residuum_get_last_error(residuum_handle h, int* param_index, const char** msg);

residuum_status residuum_prepare(residuum_handle h, residuum_role role, residuum_op op, int64_t rows, int64_t cols,
                                 const double* X, int64_t ld, residuum_prepared* out);
residuum_status residuum_dgemm_prepared(/* A 或 B 可为 prepared */ ...);
residuum_status residuum_release(residuum_handle h, residuum_prepared p);
```

**行为约定：**
- 头文件是纯 C11，可被 C 与 C++ 包含；除 `<stddef.h>`、`<stdint.h>` 与 CUDA 的 `cudaStream_t` 定义外不包含其他头。
- `struct_size` 规则：库接受比自己小的 struct（缺的字段取默认），拒绝比自己大的且多出部分非零的 struct。
- `BOUNDED` 且 `allow_native_fallback=0` 且不可证 → `CONTRACT_UNSATISFIABLE`，C 不变（§7 表"否则报告无法满足"）。
- device pointer mode 下 alpha/beta 在设备内存：`alpha==0` 的分支判断需要读回 → 实现为"显式 fallback 到 guarded 通用路径"（不做 alpha=0 捷径，按 Task 17 表的通用行执行；这与 §12 M2"设备 scalar 支持或显式 fallback"一致），文档写明此模式下 `alpha=0` 仍会访问 A/B。
- 符号可见性：只导出 `residuum_*`；`nm -D` 不得出现其他全局符号（CUTLASS、内部命名空间）。
- 版本：`residuum_get_version(int* major, int* minor, int* patch)`；SONAME 带 major。

**必测（`tests/abi/`）：**
- [ ] 纯 C11 编译单元（`gcc -std=c11 -pedantic -Werror`）包含全部 public 头并调用每个函数一次。
- [ ] `nm -D --defined-only libresiduum.so` 的符号全部匹配 `^residuum_`。
- [ ] `struct_size` 的三种情形（小、等、大且尾部非零）。
- [ ] 每个 API 传 `NULL` handle → `NOT_INITIALIZED`，不崩溃。
- [ ] host / device pointer mode × Task 17 表的各行 → 结果正确；device mode 的 alpha=0 → 结果等于通用行公式。
- [ ] `CONTRACT_UNSATISFIABLE` 用例：C 逐字节不变。
- [ ] 错误后 handle 仍可用：一次 INVALID_VALUE 之后紧接一次合法调用 → 成功且正确。
- [ ] Graph capture（§12 M2"graph capture 的固定 plan"）：`FixedPlan` + 预分配 workspace 的一次 dgemm 被 `cudaStreamBeginCapture/EndCapture` 捕获，replay 10 次，每次换输入数据（同形状）→ 每次输出与参考逐位一致。`SyncPlan` 在 capture 中调用 → 返回 `NOT_SUPPORTED`（因为含 host 同步）。

**验收：** E1(a)；这是 G5 中与原生 API 有关的部分。

---

## Task 22：strided / batched DGEMM

**文件：** `src/blas/batched/`、`tests/gpu/test_batched.cu`。

**接口：** `residuum_dgemm_strided_batched(h, ta, tb, m, n, k, alpha, A, lda, strideA, B, ldb, strideB, beta, C, ldc, strideC, batch)` 与指针数组版 `residuum_dgemm_batched`。

**行为约定（§8"批量共享 plan 与元数据"）：**
- 整批共用一个 KernelPlan（形状相同）；scan 对每个 batch 成员独立给出 a/b（尺度不能跨成员共享）；basis 的 s 取能让**所有**成员可证的最小值；任一成员不可证 → 第一版整批走 Native（逐成员混合选路留待数据说明需要时再做，写进 STATUS）。
- 小矩阵（单成员不足一个 CTA tile）：一个 CTA 处理多个成员的调度是性能项，第一版允许"每成员至少一个 CTA"，但必须在基准里与 `cublasDgemmStridedBatched` 对比并如实报告。

**必测：**
- [ ] batch ∈ {1, 2, 17, 1000} × 形状 {4,16,33,128}³ × 每成员不同分布（成员 i 用 phi = i mod 5）→ 每个成员与单次 `gemm_ref` 逐位一致（证明尺度没串）。
- [ ] 其中一个成员含 NaN → 整批输出与 native batched 逐位相同。
- [ ] `strideC` 大于 `ldc*n`：成员之间的间隙 canary 不变。
- [ ] 指针数组版：成员指针乱序、两个成员的 A 指向同一块内存 → 正确。

**验收：** E1(a)。

---

## Task 23：全契约套件、SM86/SM89 回归、稳定性、G3/G4 验收包

**文件：** `tests/contract_suite/`、`benchmarks/gemm/{bench_m2,crossover,soak}.{cu,sh}`、`tools/autotune/`、`experiments/<日期>_m2_gates/`。

- [ ] **§7.2 测试矩阵全量落地**为一张表（`tests/contract_suite/MATRIX.md`）：设计稿每一条 → 对应测试名 → 状态。没覆盖的条目写明原因，不留空。
- [ ] 三种 accuracy policy × 全部生成器 × 形状网格（A 册 Task 14 的网格 + 四种 trans + alpha/beta 四组）：实际误差满足各自契约（全量 GMP ≤ 256³；更大抽样）；同时报告每个格子的**实际选路与 fallback 比例**（U1 的命中率结论在这里给出）。
- [ ] 交叉点扫描（给 Task 18 的 `SmallProblem` 规则提供数据）：方阵 N ∈ {64,128,256,512,1024,2048} 与 skinny K ∈ {16,…,512}，Path A vs Native 端到端（E2）；`tools/autotune` 把交叉点写成带 fingerprint 的数据文件。
- [ ] 稳定性（§11"10 分钟持续运行和能耗"）：8192 方阵循环 10 分钟，记录每次迭代时间、温度、功耗（NVML）、每 N 次做一次输出 `memcmp`（确定性）；属于 E3 的正式作业，先交计划表。
- [ ] G4（§11）：4096 与 8192 方阵对"最强同精度基线"（cuBLAS emulation、GEMMul8、cuBLAS native 中在该点最快且精度不差于我方者）按 E2 判定是否 ≥10%。
- [ ] SM89 / SM86：无硬件 → 只交 `compile-only` 的构建日志并在 README 标注"仅编译"（D9）。有硬件 → 同一套 contract_suite 全跑 + 一组基准。
- [ ] `summary.md`：G3、G4 逐条证据；未达到的照 §11 末段写可收缩的定位，交用户决定。

**M2 Exit（§12）：** G3/G4；"不保证所有 shape 都加速，但所有声明支持的 shape 正确"。**决策点 D-M2（用户）。**

---

# M3 — Zero-code adoption

## Task 24：LD_PRELOAD cuBLAS interposer（Gate G5）

**文件：** `src/interpose/cublas/{interpose.c, state_probe.c}`、`tests/abi/interpose/`、`docs/interpose.md`。

**行为约定（§9.2）：**
- 独立的 `libresiduum_interpose.so`，只在环境变量 `RESIDUUM_INTERPOSE=1` 时生效；未设置时每个被拦截符号直接跳到真实符号（零行为变化）。
- 第一版只拦截 `cublasDgemm_v2`（及 64-bit 变体，若 gpu-host 的 `libcublas.so.13` 导出）。导出符号清单以 `nm -D /usr/local/cuda-13.4/lib64/libcublas.so.13` 实际输出为准，记入 `docs/interpose.md`。
- 真实符号用 `dlsym(RTLD_NEXT, …)` 解析；线程局部 reentrancy guard：RESIDUUM 内部的 Path C 调用 cuBLAS 时不得再次进入拦截逻辑。
- 从调用方 handle **只读**取：stream、pointer mode、math mode / 模拟设置、是否处于 graph capture。任何一项读不出来或值不认识 → 透传（Global Constraint 18）。绝不调用调用方 handle 的任何 setter。
- 映射：每个 `cublasHandle_t` 懒创建一个 `residuum_handle`（弱映射表，`cublasDestroy` 被调用时一并销毁——因此 `cublasDestroy_v2` 也要拦截，仅用于清理）。
- 状态码：RESIDUUM 的状态映射回 `cublasStatus_t`；RESIDUUM 内部任何非成功状态 → **透传给真实 `cublasDgemm_v2`**（此时尚未写 C，Global Constraint 17）。
- graph capture 中的调用 → 透传。

**必测：**
- [ ] 未设环境变量：一个调用 `cublasDgemm_v2` 的测试程序在 preload 前后输出逐位相同。
- [ ] 设环境变量：可证输入 → diagnostics 文件显示走了 Path A，输出满足契约；NaN 输入 → 输出与无 preload 时逐位相同。
- [ ] 调用前后对比调用方 handle 的全部可读状态（stream、pointer mode、math mode、atomics mode 等）→ 完全相同。
- [ ] 递归保护：在 gdb 或计数器下确认 Path C 的内部 `cublasDgemm` 调用未进入拦截路径（计数器 = 1）。
- [ ] 多线程：8 线程各自 handle 各跑 100 次 → 全部正确，无死锁。
- [ ] device pointer mode、非默认 stream、capture 中调用 → 行为与真实 cuBLAS 一致。
- [ ] 错误注入（环境变量强制 RESIDUUM 在认证后、执行前返回错误）→ 结果由真实 cuBLAS 给出，C 正确。
- [ ] 静态链接 cuBLAS 的程序 → 文档写明不拦截，并有一个测试确认"不拦截且不崩溃"。

**验收：** E1(a)；§11 G5："不改原 handle；错误注入无静默损坏"。

---

## Task 25：host CBLAS / Fortran 适配器 + JSON diagnostics

**文件：** `src/interpose/{cblas,fortran}/`、`src/runtime/diagnostics/json.cu`、`tests/integration/host_blas/`、`experiments/<日期>_host_breakeven/`。

**行为约定（§9.2）：**
- `cblas_dgemm` 与 `dgemm_`：独立 opt-in 库；LP64 与 ILP64 是两个不同的 .so，符号不混（§9.2"LP64/ILP64 分开 ABI"）。
- 盈亏平衡：是否上 GPU 由"实测的传输 + 同步 + 计算 < 原 BLAS 时间"的数据文件决定（`tools/autotune` 生成，带 fingerprint）；**没有数据文件时一律透传原 BLAS**。
- row-major CBLAS 通过恒等变换映射到 column-major 内核。
- JSON diagnostics（§12 M3）：环境变量指定输出文件；每次调用一行 JSON（形状、计划、选路、fallback 原因、分阶段时间）；写文件不得发生在计时区间内。
- runtime budgets：`performance/balanced/background` 三档只改 workspace 预算、单次 kernel 的工作量上限、stream priority（§9.3）；**测试必须证明三档的输出逐位相同**。

**必测：**
- [ ] LP64 / ILP64 各自：四种 trans × row/column-major × alpha/beta 四组 → 与参考 BLAS（系统 OpenBLAS 或参考实现；具体用哪个由施工方查 181/gpu-host 上现有的并写明）误差在契约内。
- [ ] 无数据文件 → 100% 透传（计数器）。
- [ ] 三档 budget → 输出 `memcmp` 相同。
- [ ] 盈亏平衡表：N ∈ {256,…,8192} 的 host 端到端（含 H2D/D2H）vs 原 BLAS，E2。

**M3 Exit：** G5。

---

# M4 — BLAS-3 & complex

每个算子独立过 G3/G4/G5（§12 M4"避免把 DGEMM 性能外推到全 BLAS"）。每个 Task 的结构相同：CPU 精确参考（GMP）→ GPU 实现与 CPU 规格逐位一致 → 契约套件 → 与 cuBLAS 同算子基准。

## Task 26：SM89 / SM86 移植（需要 D9 的硬件）

- [ ] `src/kernels/sm89/`、`sm86/`：同一 CuTe 骨架按架构实例化；Task 6 的探针与 Task 7 的 roofline 在新硬件上重跑。
- [ ] 全部 gpu 标签测试 + contract_suite 在新硬件通过（逐位判据不变）。
- [ ] **跨架构逐位一致性**单独报告：同一输入、同一 KernelPlan（强制相同 s、qA、qB、epilogue 顺序）在 SM120 与 SM89/86 上的输出 `memcmp`。Path A 全整数 + 固定 epilogue 顺序，预期相同；若不同，定位到具体阶段并报告（§7"跨 GPU…一致另列认证目标"）。

## Task 27：ZGEMM（4M 基线 → 2M 实验）

**行为约定（§8 P1）：**
- **4M**：$C_r=A_rB_r-A_iB_i$，$C_i=A_rB_i+A_iB_r$。锁定做法：实部、虚部各自在**整数域**合并后再 CRT/pack——即 A 的实部虚部共用行指数 $a_i$、B 共用列指数 $b_j$，$Z_r=X_rY_r-X_iY_i$ 在 residue 域逐模相减，一次 CRT、一次 RNE。唯一重构条件相应变为 $P>2\cdot2K\,UV$（两项之和，施工方在 `contracts.md` 写出推导）。不允许"四个独立 DGEMM 再做 FP64 加减"作为最终实现（那会多两次舍入并在消去时丢精度），但可以作为对照基线。
- **2M**（"独立验证 2M Gaussian modular 路径及尺度不对称 fallback"）：先交数学 ADR（在哪些模数下 $-1$ 是二次剩余、如何映射、范围证明），验收方审过再写；与 4M **逐位一致**是硬性要求；实部虚部尺度严重不对称导致不可证时 fallback 到 4M。
- 共轭/转置：`N, T, C` 三种；`C` 在 encode 阶段对虚部取负。
- alpha/beta 为复数：epilogue 的运算顺序在 `contracts.md` 锁定（复数乘法展开为实数 fma 的具体顺序）。

**必测：** 复数版的 Task 14/16/17 网格（形状、trans 9 种组合、尾部、特殊值）；与 GMP 复数精确参考的认证界；4M ≡ 2M 逐位；强消去用例（$A_rB_r\approx A_iB_i$）下与"四次 DGEMM 基线"对比 ULP，展示整数域合并的差别。complex throughput 按 $8MNK/t$ 报告（§11）。

## Task 28：DSYRK / ZHERK

**行为约定：**
- 只计算并只写 `uplo` 指定的三角（含对角）；另一三角**逐字节不变**（§7.2"不修改未使用的 C 三角区域"）。
- $A$ 只编码一次，行侧与列侧共用同一组 residue 平面与同一组指数（$a_i$ 同时作为行、列尺度；位数预算 L3 退化为 $2q\le t$）。
- 结果的数学对称性：$Z_{ij}=Z_{ji}$ 在整数域精确成立，故若用户分别以 upper、lower 调用，两次输出互为转置且**逐位相等**——作为测试。
- ZHERK：对角元虚部输出为精确 +0；beta 为实数（BLAS 语义）；`C` 输入的对角虚部被忽略。
- tile 调度只覆盖三角内的 tile；跨对角线的 tile 用 predication。

**必测：** uplo × trans × 形状（含 N 非 tile 倍数、K ∈ {1,65,1000}）× alpha/beta；未用三角 canary；upper/lower 互为转置逐位相等；ZHERK 对角虚部 == +0；认证界（GMP）。基准对 `cublasDsyrk`（及其 13.5 的 Ozaki-II 版本，若 D8 提供了 13.5）。

## Task 29：DTRSM / ZTRSM

**行为约定（§8 P1"块三角求解 + GEMM update；对角 solve 保证准确度，不把逆矩阵当默认"）：**
- 递归/分块：对角块用 native FP64 三角求解（cuBLAS native handle 或自写的小块 substitution）；非对角更新 $B_2\leftarrow B_2-A_{21}X_1$ 用 RESIDUUM DGEMM（alpha=-1, beta=1，Task 17）。
- 块大小是性能参数，由实测选，写进 autotune 数据；没有数据时用 cuBLAS native `trsm` 全程透传。
- 不显式求逆。
- 契约：TRSM 的误差不是 L10 型的逐元素界；报告 normwise backward error $\|AX-\alpha B\|/(\|A\|\|X\|+|\alpha|\|B\|)$ 与 cuBLAS native trsm 的同一指标并排，**判据是"不差于 native 的 backward error 的量级"这种说法不可验收**，因此本 Task 的硬性判据只有：(i) 每个 GEMM update 自身满足其契约（复用 Task 18 的认证）；(ii) side/uplo/trans/diag 16 种组合的结果与 GMP 有理数精确解的 backward error 被完整报告。是否设阈值交用户看数据后定。

**必测：** 16 种组合 × 形状 × unit/non-unit；`diag=U` 时不读对角元（填 NaN 验证）；病态三角阵（条件数 1e12）与良态各一组的 backward error 报告。

## Task 30：M4 验收包 + INT4/FP8 消融

- [ ] 每算子一份 G3/G4/G5 的 `summary.md`（结构同 Task 23）。
- [ ] INT4、FP8 exact-integer mapping（§5.5、§12 M4）：仅当 Task 6 风格探针确认 SM120 上可用。每项先交"整数范围证明"ADR（FP8 的哪些格式/取值能精确表示乘积与累加），验收方审过再写；必须与 INT8 路径逐位一致后才进性能表。

---

# M5 — Device-resident LAPACK（Gate G6）

## Task 31：POTRF / POTRS

**行为约定（§8.1）：**
- 右视分块 Cholesky，全程设备端：对角块 panel 分解用 native FP64（cuSOLVER 或自写小块）；`TRSM`（Task 29）；trailing update 用 `DSYRK`（Task 28）。
- 非正定：在 panel 分解处检测，返回 `info = k`（LAPACK 语义），不得输出 NaN 而不报错。
- lookahead（独立 stream + event）作为实验开关，默认关；开关前后输出必须逐位相同。
- 块大小来自 autotune 数据；无数据时整体透传 cuSOLVER。

**必测：** N ∈ {64, 1000, 4096} 的 SPD 矩阵（随机 $A^TA+\delta I$、Hilbert 类病态）；upper/lower；非正定矩阵 → 正确 info；factorization residual $\|A-LL^T\|_F/\|A\|_F$ 与 cuSOLVER `potrf` 并排报告；POTRS 对 1/16/64 个 RHS 的 backward error $\eta$（§8.1 公式）报告。

## Task 32：GETRF / GETRS

**行为约定：**
- 部分主元，panel 在 GPU 上做（pivot 搜索、行交换），不搬到 CPU（§8.1）。panel 用 native FP64。
- 行交换作用于整行（含已分解部分），与 LAPACK `ipiv` 语义一致（1-based）。
- trailing update = RESIDUUM DGEMM（alpha=-1, beta=1）。
- 奇异：`info = k`，继续完成分解（LAPACK 语义）。

**必测：** 随机稠密、对角占优、需要大量换行的置换矩阵扰动、精确奇异矩阵；`ipiv` 与 cuSOLVER `getrf` 在无平局主元的输入上**相同**（平局时允许不同，测试输入避免平局）；$\|PA-LU\|_F/\|A\|_F$、pivot growth 报告；GETRS 的 $\eta$。

## Task 33：混合精度 iterative refinement + G6 验收包

**行为约定（§8.1）：**
- 保存原始 A、b；残差 $r=b-A\hat x$ 用**可信路径**计算：native FP64，或 RESIDUUM 在"所有行列 exact / `NATIVE_COMPAT` 可证"时的 Path A（Global Constraint："不能用与近似因子相同且未验证的误差掩盖失败"）。
- 停止准则的三个量（backward error $\eta$、停滞、iteration cap）是 API 参数，由调用方给；库不内置默认阈值以外的东西——默认值取 LAPACK `dsgesv` 的做法：$\eta\le\sqrt{n}\cdot\epsilon$（$\epsilon=2^{-53}$）与最多 30 次迭代，出处写进文档。
- 升级路径：未收敛 → 用 native FP64 重新分解并求解（failure escalation），返回的 `iter` 为负以示发生了升级（同 `dsgesv` 约定）。

**必测：** 良态系统 → 收敛且 `iter ≥ 0`；条件数 ~1e15 的系统 → 触发升级且最终解与纯 native 求解器逐位相同；精确奇异 → 正确 info；1/16/64 RHS。

**G6 验收包（§11）：** residual、backward error、failure escalation 的测试日志；端到端时间对 cuSOLVER native（E2）；**只有在至少一个匹配基线上按 E2 判定更快时，文档才可使用"加速"一词**；不把近似分解的吞吐称作原生 FP64 FLOPS（§8.1）。

---

# M6 — Application & research branches（只列入口，不拆 Task）

设计稿明确这些"不阻塞产品主线"（§0.1、§8.2）。M5 结束后由用户点名再各自出计划。每条的入口交付物：

| 分支 | 入口交付物 | 前置 |
|---|---|---|
| PySCF / 量化张量收缩（§12 M6） | 一个真实工作负载的 BLAS 调用剖面（哪些 GEMM、形状分布、操作数复用次数），再决定是否值得接 | Task 19 PreparedMatrix、Task 25 |
| xTB / Hessian 分解 | 同上，先测 BLAS 调用占比 | M5 |
| Persistent RNS（§8.2） | GEMM→AXPY→GEMM 小图的 correctness demo + 与单独调用的对比；数学 ADR 先行 | M2 |
| tile-level adaptive modulus（§6.3） | 每 tile 的唯一重构证明 ADR；实现后与全局 basis 逐位一致 | M1 |
| CORRECT_ROUND / exact rounding | 数学 ADR：何时 Path A 的输出已是正确舍入（全 exact 行列时成立，A 册 Task 4 已有测试）以及一般情形所需的 superaccumulator | M2 |
| FP128 | 仅文献调研 | — |
| Prior-art review（§13 末段） | 在任何对外的 novelty 表述之前完成 | — |

---

## 全计划的决策点一览（施工方在这些点停下等用户）

| 点 | 位置 | 用户决定什么 |
|---|---|---|
| D3–D8 | A 册"待定"表 | 环境、依赖、许可证、git |
| MMA 探针失败 | A 册 Task 6 | SM120 上 atom 不可用时换什么骨架 |
| G1 < 80% | A 册 Task 10 | 继续优化还是先往下走 |
| G2 (iii) 不成立 | A 册 Task 12 | §14 的哪条降级路线 |
| D-M1 | A 册 Task 15 | 进 M2 / 调整内核 / 收缩定位 |
| U1–U3 | B 册 Task 18 前 | 契约的认证口径 |
| D-PathB | B 册 Task 20 | Path B 进主线与否 |
| D-M2 | B 册 Task 23 | G4 结果与定位 |
| TRSM 阈值 | B 册 Task 29 | 是否给 backward error 设硬阈值 |
