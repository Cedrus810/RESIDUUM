# RESIDUUM

项目长期维护遵循[兼容边界与变更验证决策](docs/adr/0005-long-term-infrastructure.md)。

面向消费级 NVIDIA GPU 的 FP64 加速库（全部计算单元都是后端，见[设计稿 v0.2](RESIDUUM_design_v0.2.md)），施工中。版本 0.0.0，许可证待定。暂无 GPU 实测性能，尚未发布稳定 ABI。

当前可用的是内部 CPU 参考库 `residuum_reference`。它针对有限 binary64 输入、正维度、列主序 NN、α=1、β=0，实现定点量化、INT8 余数编码、分块点积、精确 CRT 与一次最近偶数舍入。量化有损时，输出只保证按量化后的整数积舍入。参考实现保留中间平面，供小规模校验使用。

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
