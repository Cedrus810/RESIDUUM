# D2 · gpu-host GPU 试测计划

按 [D 册施工计划](../../docs/plans/2026-12-27-residuum-construction-plan-D-fp32.md) 第 4 节，在写融合内核之前先测各阶段成本预算。

## 1. 形状集（合成数据，待真实 MLIP 模型形状到位后替换主表）

- 方阵（`NT` 与 `NN`）：`2048³`、`4096³`、`8192³`（6 组）
- 矩形（`NT` 与 `NN`）：`M ∈ {4096, 32768}` × `N ∈ {128, 256}` × `K ∈ {128, 256}`（16 组）
- 合计 22 组，均标注 `source=synthetic`。程序支持 `--shapes path.csv` 直接接入后续真实模型形状。

## 2. 测量项

每组测 11 轮（每轮自适应重复至 ~25 ms），记录中位数：
1. `fp32_native`：cuBLAS 原生 FP32（`CUBLAS_DEFAULT_MATH`，禁用 TF32 与模拟）
2. `tf32_single`：单次 TF32（`CUBLAS_TF32_TENSOR_OP_MATH`，诊断对照）
3. `pack_A`：按行扫描 + 3 片 INT8（$b=8$ 带进位拆分）打包
4. `pack_B`：`NT` 按行打包；`NN` 按列扫描 + 转置 3 片打包
5. `int8_1x`：单次预编码 INT8 GEMM（`CUDA_R_8I → CUDA_R_32I`，`CUBLAS_COMPUTE_32I`）
6. `int8_6x`：6 次 INT8 GEMM 累加到 3 层 `int32` 缓冲（含 `beta=1` 读写）
7. `merge`：精确 `int64` 合并 3 层缓冲并 `ldexpf` 舍入为 FP32
8. `e2e_prepared`：`pack_A + int8_6x + merge` 整链端到端（固定权重稳态）

## 3. 正确性门禁与运行命令

运行前先执行 `--check`（4 组 `NT/NN` 小中矩阵），核对 GPU 6×INT8 整链相对 FP64 精确解的 RMS 误差 `< 2e-6` 且与原生 FP32 同量级。

在 gpu-host 同步目录执行（脚本自带 30 秒空闲检测，不与别人抢卡）：

```bash
bash experiments/2026-12-28_fp32_d2/run.sh /path/to/residuum/build_d2 raw
python3 -I experiments/2026-12-28_fp32_d2/report.py experiments/2026-12-28_fp32_d2/raw/budget.csv \
  > experiments/2026-12-28_fp32_d2/raw/report.md
```

中等宽度补测（D3 设计稿第 2 节，形状在 [shapes_mid.csv](shapes_mid.csv)，32 组：`M ∈ {2048, 4096, 16384, 32768}` × `N, K ∈ {512, 1024}` × `NT/NN`）：

```bash
bash experiments/2026-12-28_fp32_d2/run.sh /path/to/residuum/build_d2 raw_mid --shapes experiments/2026-12-28_fp32_d2/shapes_mid.csv
python3 -I experiments/2026-12-28_fp32_d2/report.py experiments/2026-12-28_fp32_d2/raw_mid/budget.csv > experiments/2026-12-28_fp32_d2/raw_mid/report.md
```

第一批（22 组）预计占卡时间：约 2–3 分钟（22 形状 × 8 阶段 × ~0.3 s + 预热与校准）。
