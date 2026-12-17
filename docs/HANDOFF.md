# RESIDUUM 交接 · 2026-12-16 晚

只记当前在哪、下一步、指针。推导和结果见正式文档。

## 1. 必读（按顺序）

1. `RESIDUUM_design_v0.2.md`：设计稿。v0.1 原文保留给 A/B 册的 `§` 引用。
2. `docs/adr/0006`（范围）、`0007`（算术计划 IR、各单元岗位、已纠正的说法）。
3. `docs/STATUS.md`：施工进度与证据链接。
4. `docs/plans/` 的 A / B / C 三册施工计划。C 册是多后端部分（C0–C7、Track N / D）。
5. `docs/acceptance/`：Task 0–6 验收记录；C0 / C1 审阅与复审记录。

**ncu：** fulda 上 `cyanus` 账号没有 GPU 性能计数器权限（`ERR_NVGPUCTRPERM`），不改系统权限。需要 ncu 时把完整命令交给用户跑，用户原话（2026-12-16）：「你之后给我 我给你扫。」

**角色：** Claude 负责写施工计划和验收，施工方负责实现。用户原则（2026-12-16）：「有啥用啥」「压榨 没一点算力」，按净收益分岗位，峰值不相加。git 以后再说，用户原话「git 之后会有的。。。  不着急」。

## 2. 当前在哪

| 项 | 状态 |
|---|---|
| A 册 Task 0–6 | 独立验收通过 |
| C1 TC 数值探针 + 满幅补测 | 通过。W = 24 可写入 ADR-0010（FP16 / BF16 / TF32 / E4M3 / E5M2 / MXFP8 → FP32；MXFP4 除外）；FP32 累加平局时取向零一侧 |
| C0 正式测速 | 19:45–19:55 完成，见 `docs/acceptance/2026-12-16_c0_results_review.md`；显存带宽 B1 已修复并重测（读 1700 GB/s，`experiments/2026-12-16_c0_mem_rerun/`），验收方改了 `roofline.cu` 的带宽网格 |

本窗口按用户「那么你 handoff 然后跑起来」直接上机。上机前对施工方代码做了复审中的两处最小修改：
- R1 `benchmarks/micro/measure.py`：稳态不达标、工作量不平衡只标记状态（`unsteady` / `unbalanced`），不再中止；单个模式出错记为 `rejected:<原因>` 后继续跑下一个。GPU 被他人占用时仍然停止。`test_measure.py` 相应调整，7/7 通过。
- R2 `benchmarks/micro/operands.cuh`：FP16 / BF16 / TF32 的随机幅度从 ±31 改为 ±255。

## 3. C0 已完成，以下为历史运行信息

- **命令：** `bash benchmarks/micro/run_micro.sh --measure experiments/2026-12-16_c0_fulda`（fulda，`ssh cyanus@192.168.4.199`）。
- **PID：** 1405960，记录在 `experiments/2026-12-16_c0_fulda/pids.txt`。实际用时 655 秒。
- **历史查进度命令：** 在 fulda 上运行 `ps -o pid,etime,cmd -p 1405960`，以及 `tail experiments/2026-12-16_c0_fulda/run.log`。从 181 读 NFS 可能看到旧内容，以 fulda 上读到的为准。
- **产物：** `results.csv`（每个模式和输入变体一行，带 `status` 列）、`*.jsonl` 遥测记录、`*.warps.bin`、`sass.txt`、`admission.json`、`fingerprint.json`。
- **续跑：** 同一命令即可，已有的行自动跳过。原始结果保留，重测使用新目录。

## 4. 下一步

1. B1 已完成。B2：另做一次几分钟的 INT8 随机持续运行，之后再定稳态阈值。
2. [C2 条件上限初稿](../experiments/2026-12-16_ceilings/report.md) 已生成，待验收方复核和用户确认排序。B2 不阻塞相对筛选。
3. ADR-0010（切片族）定稿时写入 W = 24 及其限定条件。
4. 要用户拍板的：D4 / D5 / D8（CUTLASS、GEMMul8、cuBLAS 基线），D6 许可证，U1–U3 契约口径（B 册 Task 18 前），D-N 点名真实负载（Track N / D）。
