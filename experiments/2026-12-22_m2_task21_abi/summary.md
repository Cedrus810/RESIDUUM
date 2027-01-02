# M2 Task 21 · C 接口与动态库 · 2026-12-22

构建 [build.sh](build.sh)，测试在 gpu-host RTX 5090（驱动 620.70.10，nvcc 13.4.92）。

## 1. 交付

- 公共头文件（纯 C11，不需要 CUDA 头）：`include/residuum/{version,contract,runtime,blas}.h`。原来在这里的内部 C++ 契约移到 `src/dispatcher/planner/contract.h`。
- 实现 `src/runtime/api.cu`：参数与版本检查，异常不出边界。
- `libresiduum.so`：SONAME `libresiduum.so.0`，用 `src/runtime/exports.map` 只导出 `residuum_*`。CMake 目标 `residuum::residuum`（`RESIDUUM_ENABLE_CUDA=ON`）。
- `tests/abi/layout.c` 用 `_Static_assert` 锁定结构体字段位置，新字段只能加在末尾。

## 2. 与 B 册不同的地方

- **设备端标量**：B 册让 α = 0 在设备指针模式下也访问 A/B。普通调用本来就要等一次 GPU，所以把 α、β 读回来，规则与主机标量完全相同，α = 0 时不碰 A/B。只有固定计划按 B 册的通用公式算。
- **`allow_native_fallback = 0` 的固定计划**：调用时无法知道能否证明，所以返回 SUCCESS，证明失败时 C 不变，由 `residuum_get_diagnostics` 报告。

## 3. 验证

| 项 | 结果 |
|---|---|
| [C11 客户端](raw/c_client.log)：每个函数真实调用一遍；NULL 句柄返回 NOT_INITIALIZED | 通过 |
| `struct_size`：短、等长、长且尾部为零或非零，输出不越界 | 通过 |
| α/β 表：主机与设备标量，普通与固定计划 | 132 例逐位一致 |
| 错误：不可满足时 C 不变；13 个参数位置；出错后句柄可用 | 通过 |
| 预编码操作数；graph 重放 2 × 10 次，中途改设备标量 | 逐位一致 |
| 导出符号、memcheck | 只有 `residuum_*`；0 errors |
