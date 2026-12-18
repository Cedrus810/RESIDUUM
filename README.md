# RESIDUUM

项目长期维护遵循[兼容边界与变更验证决策](docs/adr/0005-long-term-infrastructure.md)。

面向消费级 NVIDIA GPU 的 FP64 加速库（全部计算单元都是后端，见[设计稿 v0.2](RESIDUUM_design_v0.2.md)），施工中。版本 0.0.0，许可证待定，尚未发布稳定 ABI。

当前已落地：
- **内部 CPU 参考库 `residuum_reference`**：针对有限 binary64 输入、正维度、列主序 NN、α=1、β=0，实现定点量化、INT8 余数编码、分块点积、精确 CRT 与一次最近偶数舍入。
- **M1 SM120（RTX 5090）GPU DGEMM 原型**（`dgemm_m1`，支持域 `α=1, β=0, NN, 列主序, s=16`）：已完成 `scan/encode`（Task 9）、`modgemm`（Task 10）、V0（Task 11）与 V1 融合 CRT（Task 12），小形状与 CPU `gemm_ref` 逐位一致，`512³`（6 分布）与 `2048³`（`uniform`/`phi=4`）V0 与 V1 全矩阵 `memcmp` 一致，`512³–8192³` 经 4096 点精确 `exact_gemm_bits` 核对（`uniform` 全部 4096/4096 为 `0 ULP`）。RTX 5090 实测 **`uniform [-1,1)`** 端到端有效 FP64 吞吐（同精度甚至更优，V0 `0 ULP` vs cuBLAS-Emu `1 ULP`）：`2048³` **17.82 TFLOP/s**（10.7× 原生，+68.3% 领先 cuBLAS 13.8.0 Ozaki 模拟）、`4096³` **25.69 TFLOP/s**（15.1× 原生，+47.1%）、`8192³` **27.75 TFLOP/s**（16.3× 原生，+10.5%）。注意：`certify` 仅保证 CRT 无溢出重构而非 FP64 输出精度，宽动态范围（`phi=2/4`）下固定 `s=16` 精度不足（`~1e-11`），自适应增模与 `Scale2D`/`OutlierSplit` 待 M2 实现。详见 [STATUS](docs/STATUS.md) 与 [实机报告](experiments/2026-12-18_task12_fulda/summary.md)。

## 本机复现

需要 CMake ≥ 3.26、Make、C11、C++20。测试附加 GMP、GMPXX 和 MPFR。Python 参考使用 NumPy。

```sh
cmake --preset cpu-181
cmake --build --preset cpu-181
ctest --preset cpu-181 -L unit
python3 -B -m unittest discover -s tests/integer_oracle
```

没有 GMP、MPFR 或 Python 时，仍可运行最小回归检查。

```sh
cmake -S . -B build/core -DRESIDUUM_ENABLE_ORACLE=OFF -DRESIDUUM_ENABLE_CUDA=OFF
cmake --build build/core
ctest --test-dir build/core -L core --output-on-failure
```

仅构建 CPU 参考库可用 `cmake -S . -B build/reference -DBUILD_TESTING=OFF` 和 `cmake --build build/reference`，不依赖 GMP、CUDA 或 Python。全流程检查用 `python3 -B tools/golden/run_g0.py`，会刷新本机预设构建缓存、重做测试并写入当日实验日志，另需本机 NVCC。

## 阅读顺序

- [进度与证据](docs/STATUS.md) · [分层施工与验收](docs/FOUNDATION.md)
- [设计稿 v0.2](RESIDUUM_design_v0.2.md) · [原始 RFC v0.1](RESIDUUM_design.md) · [M0–M1](docs/plans/2026-12-16-residuum-construction-plan-A-m0-m1.md) · [M2–M6](docs/plans/2026-12-16-residuum-construction-plan-B-m2-m6.md)
- [CPU 入口](src/arithmetic/reference/gemm_ref.h) · [来源](docs/PROVENANCE.md)
