| 量 | 方法 | 完成 | 秒，中位数 [p10, p90] | 比最快的原生 | 能量差最大 Ha | 迭代 | 显存峰值 GiB |
|---|---|---|---|---|---|---|---|
| SCF E | emulated-eager@cutensor | 1/1 | 5.25 [5.25, 5.25] | 0.96× | 1.8e-10（**变差**） | 14 | 25.7 |
| SCF E | gemmul8-15@cutensor | 1/1 | 3.35 [3.35, 3.35] | 1.51× | 7.9e-11 | 14 | 27.2 |
| SCF E | gemmul8-20@cutensor | 1/1 | 3.42 [3.42, 3.42] | 1.48× | 1.2e-11 | 14 | 27.7 |
| SCF E | native@cutensor | 1/1 | 5.06 [5.06, 5.06] | — | 0.0e+00 | 14 | 25.7 |
| SCF E | residuum@cutensor | 1/1 | 4.20 [4.20, 4.20] | 1.20× | 1.2e-11 | 14 | 28.1 |
| MP2 correlation | emulated-eager@cutensor | 1/1 | 4.77 [4.77, 4.77] | 1.17× | 1.0e-12 | — | 25.7 |
| MP2 correlation | gemmul8-15@cutensor | 1/1 | 2.87 [2.87, 2.87] | 1.94× | 0.0e+00 | — | 27.2 |
| MP2 correlation | gemmul8-20@cutensor | 1/1 | 2.97 [2.97, 2.97] | 1.87× | 0.0e+00 | — | 27.7 |
| MP2 correlation | native@cutensor | 1/1 | 5.56 [5.56, 5.56] | — | 0.0e+00 | — | 25.7 |
| MP2 correlation | residuum@cutensor | 1/1 | 3.44 [3.44, 3.44] | 1.62× | 0.0e+00 | — | 28.1 |

0_residuum@cutensor，第一轮的全部调用（含预热的那一遍）：

- 模数分布：18 模 28 次，19 模 1838 次，20 模 1910 次，21 模 339 次，22 模 201 次，23 模 273 次，24 模 295 次
- 修补过元素的调用：4 次
- 走原生：small problem 1028 次，not provable 8 次
