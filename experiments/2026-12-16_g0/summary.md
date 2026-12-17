# G0 施工方自验 · 2026-12-16

181 上执行 `python3 -B tools/golden/run_g0.py`，耗时 71.99 s。[完整记录](run.log) 包含每条命令、时间和输出。施工方自验通过，独立验收方尚未签收。范围为 M0 算术和设备编译，不含 GPU 正确性或性能。

## 构建与运行

| 命令 | 结果 | 日志 |
|---|---|---|
| `cmake --preset cpu-181 --fresh` | GNU 16.2.1，配置完成 | 2–17 |
| `cmake --build --preset cpu-181 --clean-first` | 静态参考库与五个测试目标 | 18–40 |
| `ctest --preset cpu-181 -L unit` | 100% tests passed, 0 tests failed out of 5 | 41–58 |
| `python3 -B -m unittest discover -s tests/integer_oracle` | Ran 25 tests，OK | 59–64 |
| `python3 -B tools/golden/dump_golden.py --out build/golden-replay` 后运行 `diff -qr tests/integer_oracle/golden build/golden-replay` | 目录内容逐字节一致 | 65–66 |
| `cmake -S . -B build/missing-gmp -DRESIDUUM_ENABLE_ORACLE=ON -DGMP_INCLUDE_DIR=` | 预期失败，Missing GMP headers or library for RESIDUUM_ENABLE_ORACLE | 67–72 |
| `cmake --preset compile-only-sm89-sm86` 与对应 build | NVCC 为 SM89/86/120 生成 device_check 对象 | 73 至末尾 |

## 必测映射

下列项本轮全部通过。Release 构建以 CHECK 判定失败，不依赖 assert。

| Task | CTest | 覆盖与判据 |
|---|---|---|
| 0 | version | C11 与 C++20 同时包含 0.0.0 版本头并链接 |
| 1 | binary64 | 21 万次位模式抽样，含 10 万次指数域为零的抽样，非有限跳过往返。分类另测 |
| 1 | binary64 | 57 个定向、4 万个 1–200 bit 和 4000 个扩展随机样本。半偶、sticky、跨 limb、进位、次正规、符号、DBL_MAX、上溢逐位对照 Python 与 MPFR 53 bit + subnormalize |
| 2 | quantize | 433 个向量，覆盖精确整数、次正规、±0、15.5 取到 16、q=127，逐个比对 a、exact、整数、符号 |
| 2 | quantize | GMP 有理数量化误差与 exact 零误差，随机分成 2/3/7 组后乱序合并 |
| 3 | rns_crt | s=2..24 的 JSON 导出逐项比对，1/25 拒绝。每个不同模数的 INT32 定向边界及百万次随机，256 个带符号整数 × 16 模数 |
| 3 | rns_crt | 六套基表共 18078 例，覆盖 ±half 相邻值及跨 limb。CRT-E、独立 Garner、GMP 模和与原整数相同。每例破坏一个分量后检测差异 |
| 3 | rns_crt | 所有表的 p−1 最坏和，每次加权后与 GMP 对照 |
| 4 | gemm_ref | s=16 的五个 K 预算含 K=64 的 58/59，P=15 拒绝，极大 2KUV 不环绕 |
| 4 | gemm_ref | 16 组矩阵含 5 个 phi、HPL、uniform、行尺度、消去、稀疏、正态、秩亏、次正规、近上溢、零、精确整数。检查尺度、exact、X/Y、编码平面、模积、Z、输出 bits |
| 4 | gemm_ref | GMP 核对 X·Y 与 L10 量化及输出界。GMP 精确 dyadic 累加和自适应位宽 MPFR 独立累加，最终与 Python 精确点积逐位核对 |
| 4 | gemm_ref | 11×50×6 全 exact 与精确参考相同。16×64×16 uniform 固定 seed 10 最大 ULP ≤1，仅限此样本 |
| 4 | gemm_ref | K=133119/133120/133121/140000 正负极值，最后一组另用精确点积对照。s=2 强制 20/20 拒绝，自动预算通过 |
| 4 | gemm_ref | NaN、±Inf 拒绝且 C 不变，ld padding 含 NaN 与输出 canary。C++ 生成器覆盖全部分布及 tie、最小正规等构造 |

Python 参考负责独立生成期望数据，GMP 使用输入 double 的精确有理表示。GMP 点积将数值转换成 2^-1074 的整数倍，累加后经足够位宽 MPFR 一次转换为 binary64。另一实现直接以 MPFR 精确 FMA 累加，要求每次无舍入。两条 C++ 路径共享 MPFR 最终转换，Python 另用整数舍入。重放比对为本机自验，未模拟外部验收。
