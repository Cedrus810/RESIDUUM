# 来源登记

| 来源 | 是否复制 | commit SHA | 许可 | 修改路径 |
|---|---|---|---|---|
| [Ozaki, Uchino, Imamura, Ozaki Scheme II, arXiv v1](https://arxiv.org/html/2504.08009v1) | 否，整数模乘法与实验分布的设计背景 | 论文版本 v1 | 未引入代码 | 无 |
| 本仓库原创验收参考、生成器与基表 | 未修改；通过导出器产生测试数据 | 未查询 | 待定 | tools/golden、tests/integer_oracle/golden |
| 本仓库 RFC 与 A/B 施工稿 | 按规格独立编写 | 未查询 | 待定 | src/arithmetic、tests、include、CMake 配置 |
| 本机 GMP/GMPXX、MPFR | 仅链接测试 | 系统库 | 未再分发 | tests/common、tests/mpfr_oracle、tests/integer_oracle |
| [NVIDIA CUTLASS v4.9.0](https://github.com/NVIDIA/cutlass/releases/tag/v4.9.0) | 浅克隆至 `third_party/cutlass/`（不提交进主仓库） | `0383f97e16189dd5872503395e2f9be7dcf26c3f` | BSD-3-Clause | 仅引用 `include/cute/`、`include/cutlass/` 与基线对照，未修改上游源码 |

未引入 CUTLASS、GEMMul8、其他项目源码或二进制。后续将基线版本、源码位置和许可证分开登记。phi 分布尚未与具体 GEMMul8 版本比对。

## Task 6 便携工具与指令布局

- [Kitware CMake 3.31.8](https://github.com/Kitware/CMake/releases/tag/v3.31.8) 与 [Ninja 1.13.1](https://github.com/ninja-build/ninja/releases/tag/v1.13.1) 使用 Linux x86_64 官方二进制包，发布 API 提供的 SHA-256 固定在 [SHA256SUMS](../tools/fingerprint/SHA256SUMS)。仅作构建缓存，不链接进库。CMake 依赖 glibc 等系统库，Ninja 还依赖 libstdc++ 与 libgcc_s。详见运行日志的 readelf 输出。
- [NVIDIA PTX ISA 的 m16n8k32 fragment 规格](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#matrix-fragments-for-mma-m16n8k32) 用于核对有符号 INT8 输入和 INT32 输出的 lane 坐标。独立实现，未复制外部代码。

## C0 / C1

[NVIDIA PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-instructions-mma) 用于核对 MMA 指令、fragment 与 UE8M0 缩放选择器。未引入第三方内核。C1 仅为架构专用探针显式生成 sm_120a，C0 使用 sm_120。

2026-12-16 审阅修订。C0 的 MXFP8、MXFP4 共用 C1 原语，构建目标改用 compute_120a → sm_120a。C1 满幅补测沿用原核与既有输入编码、独立解码，并保留原观察批次。未引入新第三方依赖。
