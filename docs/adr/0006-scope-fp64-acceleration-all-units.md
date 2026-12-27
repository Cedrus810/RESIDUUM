# 0006 范围：消费卡 FP64 加速，全部计算单元都是后端

2026-12-16。INT8 只是手段，目标是给消费卡的 FP64 计算提速，FP32 等单元同样纳入。

## 决定

1. **项目目标**：消费卡原生 FP64 吞吐太低，RESIDUUM 要为 FP64 计算提速。INT8 RNS/CRT（Ozaki-II）只是其中一个后端，不再代表项目边界。这与 RFC §0「Algorithm-agnostic：Ozaki-II 是第一个后端，不是整个库的数学边界」一致，本 ADR 把这条从原则落实为施工范围。
2. **后端家族**：INT8 / INT4 / FP8 / FP16 / BF16 / TF32 Tensor Core，FP32 与 INT32 CUDA core，原生 FP64 单元，全部都是候选后端，具体见 C 册的后端登记表。各后端优先级由 SM120 实测 roofline 加上各自的数学 ADR 决定，不预设赢家（RFC §4.5、§5.1「按测量选择」）。
3. **RFC §6.1 Path D 的地位变了**：原文写的是「仅用于独立误差契约……绝不默认替代 C」，现改为：FP32 多字和 FP32 切片都是**一等后端**，可以被 planner 选中。两条约束保留不变：
   - 每个后端只能在它可证明满足的契约下被选中。例如 FP32×2 只有约 48 位有效尾数，没有专门证明就不得进入 `NATIVE_COMPAT`。
   - 严格契约下没有任何后端能证明时，最终回退仍是 Path C（原生 FP64）。
4. **非 GEMM 的 FP64 计算**（逐元素超越函数、规约等受 FP64 算力限制的 kernel）纳入范围，作为单独一条线。入口是对真实负载做剖面，见 C 册 Track N。
5. **门禁按后端分别判**：G1 到 G3 对每个后端单独判定。G4 比较的是「每个形状上 RESIDUUM 能被认证的最快后端」和最强同精度基线。统一用 effective FP64 TFLOP/s 计（RFC §11），不同单元的 TOPS 不得混报。

## 不变

契约优先（RFC §7）、E1 三种判据、计算 Z 时整数逐位一致、量化误差与舍入误差分开报告、机时报批（E3）、不改环境（E7）。A 册 Task 0–6 的交付不受影响，Task 9 起的 INT8 主线照常进行。

## 影响到的文档

- A 册 Global Constraint 13 按本 ADR 第 3 条解释。
- B 册 Task 18 的 `Scheme` 枚举扩展为后端登记表里的全部 ID；B 册 Task 20（Path B 实验）并入 C 册切片族。
- 施工细则见 `docs/plans/2026-12-16-residuum-construction-plan-C-fp64-backends.md`。
