# 代码入口

`/path/to/…` 是占位路径，运行前换成自己的。fulda 是测试用的 RTX 5090 机器，181 是开发机。

## 1. 入口（积分内核）

做法都一样：Python 脚本读上游 v1.8.1 源码，生成 `df64` 版，再由 `split_tasks.py` 改任务切分。上游文件不改，不认识的语句或替换次数不对就报错。

| 内容 | 位置 |
|---|---|
| K：转换、求根、逐类对比；测速 `bench.py`、剖面 `prof.sh` | `experiments/2026-12-25_df64_k/`（[记录](../experiments/2026-12-25_df64_k/summary.md)） |
| J：转换、Boys 函数、逐类对比 | `experiments/2026-12-25_df64_j/`（[记录](../experiments/2026-12-25_df64_j/summary.md)） |
| 梯度：转换、逐类对比 | `experiments/2026-12-25_df64_grad/`（[记录](../experiments/2026-12-25_df64_grad/summary.md)） |
| 任务切分 `split_tasks.py`、按类计时 `probe.py`、逐类对比 `check.sh`、排队 `run.sh` | `experiments/2026-12-25_balance/`（[记录](../experiments/2026-12-25_balance/summary.md)） |
| 换体系的四个例子 `systems.py` | `experiments/2026-12-25_df64_systems/`（[记录](../experiments/2026-12-25_df64_systems/summary.md)） |
| gpu-host 工作目录 | `/path/to/gpu4pyscf_df64`：上游源码 `gpu4pyscf/`、Python 环境 `venv/`；K 目录在那边叫 `df64_k/`，其他同名 |

库在 gpu-host 的 `gpu4pyscf/lib/`，`bench.py` 和 `systems.py` 用标签选：

| 标签 | K 和梯度 / J | 说明 |
|---|---|---|
| **`df64_p`** | `libgvhf_rys_df64_p.so` / `libgvhf_md_df64_p.so` | **最新**，构建目录 `build_prims` |
| `df64_t` | `*_kgt.so` / `*_df64_t.so` | 只切小任务，没切原函数循环，构建目录 `build_balance` |
| `df64_jkg`（`systems.py` 里叫 `df64`） | `*_kg.so` / `*_128.so` | 只换 `df64`，不切 |
| `base` | `*_base.so` | 上游原生 FP64 |
| `base_p` | `*_base_p.so` | 上游原生 FP64 加同样的切分，`build.sh native`，构建目录 `build_prims_native` |

重编顺序：先有 `experiments/2026-12-24_track_n/build_rys_df64.sh all` 的产物，然后 `df64_k/build.sh`、`2026-12-25_df64_grad/build.sh`、`2026-12-25_df64_j/build.sh`，最后 `2026-12-25_balance/build.sh`。

## 2. 入口（矩阵乘库）

| 内容 | 位置 |
|---|---|
| 驱动 | `src/blas/gemm/dgemm.{h,cu}`；`DgemmPlan::contract` 非空走契约模式，`native` 给原生回退 |
| 运行时句柄、C 接口 | `src/runtime/`，公共头 `include/residuum/` |
| planner / 认证 | `src/dispatcher/planner/` |
| 统计、下界平面、离群扫描 | `src/dispatcher/features/` |
| 模乘 GEMM | `src/kernels/sm120/int8_gemm/modgemm_tma.cuh`（主路径）、`modgemm.cu`（回退） |
| Strassen | `src/kernels/sm120/strassen/`；`DgemmPlan::strassen` 可强制开关 |
| 离群乘积 + CRT | `src/kernels/sm120/outlier/`、`src/arithmetic/crt/accumulate.h` |
| 小问题规则 | `src/dispatcher/planner/tuning.{h,cpp}`、`tools/autotune/`；重测用 `benchmarks/gemm/crossover.cu` |
| FP32 融合内核、接口 | `src/kernels/sm120/fp32/{pack,gemm_6x8}.cuh`、`src/blas/sgemm/`；测试 `tests/gpu/test_{fp32_slices,sgemm}.cu`、`tests/mpfr_oracle/fp32_reference.cpp`；构建和运行 `experiments/2026-12-29_fp32_d3/run.sh` |
| FP32 前期测速 | D0a：`benchmarks/micro/fp32_increment.cu`、`benchmarks/gemm/sgemm_shapes.cu`；D2：`benchmarks/gemm/bench_fp32_budget.cu`；脚本在 `experiments/2026-12-28_fp32_d0a/`、`2026-12-28_fp32_d2/` |
| 拦截器 | `src/interpose/cublas/`、`tests/interpose/{build,test}.sh`，说明 [interpose](interpose.md) |
| 整数内核单独核对和计时 | `benchmarks/gemm/probe_pack.cu`：`check` 能在任何 GPU 上跑（本机编 `sm_75`） |
| 契约矩阵、GEMMul8 对比 | `tests/contract_suite/test_matrix.cu`、`benchmarks/gemm/bench_gemmul8.cu`；构建和运行脚本在 `experiments/2026-12-22_m2_gates/` |
| 设计空间探针 | `benchmarks/gemm/probe_modgemm.cu`、`run_probe.sh` |
| 复数 | `src/blas/complex/`（展开、标量）、`src/kernels/sm120/complex/`（2M）、`runtime::zgemm`；2M 模数表 `tools/generate_basis/generate_gaussian.py` |
| CPU 端接入 | `src/interpose/host/`、`tests/host_blas/{build,test}.sh`、`benchmarks/host/run.sh` |
| `df64` 头文件和单测 | `include/residuum/df64.cuh`、`tests/common/test_df64.cpp`、`benchmarks/micro/{fp64_simt_poc,bench_df64_eri}.cu` |
| 协议测速 | `benchmarks/run_protocol.sh`（build / synthetic / real / capture / app），出表 `tools/report/{bench,app}_table.py` |
| 全部 GPU 测试的构建和运行 | `experiments/2026-12-23_zgemm/build.sh`（build / test / alone）、`build_abi.sh`（build / test）。除 V1 外都从源码重编 |
| CPU 回归 | `ctest --test-dir build/m2-cpu -j 12`；Python：`tests/integer_oracle/`、`tools/report/test_*.py` |
