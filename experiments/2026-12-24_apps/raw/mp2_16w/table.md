| 量 | 方法 | 完成 | 秒，中位数 [p10, p90] | 比最快的原生 | 能量差最大 Ha | 迭代 | 显存峰值 GiB |
|---|---|---|---|---|---|---|---|
| SCF E | emulated-eager@cutensor | 3/3 | 8.64 [8.64, 8.64] | 未分出胜负 | 1.3e-10（**变差**） | 11 | 26.3 |
| SCF E | emulated-performant@cutensor | 3/3 | 7.25 [7.25, 10.31] | 未分出胜负 | 1.1e-12 | 11 | 26.2 |
| SCF E | gemmul8-15@cutensor | 3/3 | 5.28 [5.28, 5.33] | 1.24× | 2.7e-11 | 11 | 29.7 |
| SCF E | gemmul8-20@cutensor | 3/3 | 6.38 [6.37, 7.67] | 未分出胜负 | 3.0e-12 | 11 | 30.8 |
| SCF E | native@cupy | 0/3，rc=[1] | — | — | — | — | — |
| SCF E | native@cutensor | 3/3 | 6.53 [6.37, 8.98] | — | 0.0e+00 | 11 | 26.3 |
| SCF E | residuum-times@cutensor | 1/1 | 5.50 [5.50, 5.50] | 不比（每次等 GPU） | 3.0e-12 | 11 | 28.2 |
| SCF E | residuum@cutensor | 3/3 | 5.43 [5.42, 5.43] | 1.20× | 3.0e-12 | 11 | 28.2 |
| MP2 correlation | emulated-eager@cutensor | 3/3 | 6.74 [6.74, 6.76] | 1.61× | 0.0e+00 | — | 26.3 |
| MP2 correlation | emulated-performant@cutensor | 3/3 | 6.65 [6.65, 6.65] | 1.64× | 0.0e+00 | — | 26.2 |
| MP2 correlation | gemmul8-15@cutensor | 3/3 | 2.94 [2.93, 2.94] | 3.70× | 0.0e+00 | — | 29.7 |
| MP2 correlation | gemmul8-20@cutensor | 3/3 | 3.27 [3.27, 3.27] | 3.33× | 0.0e+00 | — | 30.8 |
| MP2 correlation | native@cupy | 0/3，rc=[1] | — | — | — | — | — |
| MP2 correlation | native@cutensor | 3/3 | 10.88 [10.87, 10.88] | — | 0.0e+00 | — | 26.3 |
| MP2 correlation | residuum-times@cutensor | 1/1 | 3.60 [3.60, 3.60] | 不比（每次等 GPU） | 0.0e+00 | — | 28.2 |
| MP2 correlation | residuum@cutensor | 3/3 | 3.53 [3.52, 3.53] | 3.08× | 0.0e+00 | — | 28.2 |

0_residuum-times@cutensor，第一轮的全部调用（含预热的那一遍）：

- 模数分布：18 模 84 次，19 模 3325 次，20 模 1674 次，21 模 275 次，22 模 323 次，23 模 730 次，24 模 340 次
- 修补过元素的调用：5 次
- 走原生：small problem 918 次，not provable 72 次
- GPU 时间：模拟 3.32 秒（95%），small problem 0.10 秒（3%），not provable 0.06 秒（2%）
- 模拟的各阶段：multiply 1.25 秒（38%），bound 0.77 秒（23%），reconstruct 0.46 秒（14%），encode 0.40 秒（12%），scan 0.23 秒（7%），sync 0.05 秒（2%）

0_residuum@cutensor，第一轮的全部调用（含预热的那一遍）：

- 模数分布：18 模 84 次，19 模 3298 次，20 模 1674 次，21 模 271 次，22 模 346 次，23 模 749 次，24 模 329 次
- 修补过元素的调用：5 次
- 走原生：small problem 918 次，not provable 72 次
