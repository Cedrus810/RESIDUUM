| 量 | 方法 | 完成 | 秒，中位数 [p10, p90] | 比最快的原生 | 能量差最大 Ha | 迭代 | 显存峰值 GiB |
|---|---|---|---|---|---|---|---|
| SCF E | emulated-eager@cutensor | 1/1 | 4.38 [4.38, 4.38] | 0.98× | 0.0e+00 | 11 | 24.9 |
| SCF E | gemmul8-15@cutensor | 1/1 | 2.63 [2.63, 2.63] | 1.63× | 4.0e-12 | 11 | 29.2 |
| SCF E | gemmul8-20@cutensor | 0/1，rc=[1] | — | — | — | — | — |
| SCF E | native@cutensor | 1/1 | 4.28 [4.28, 4.28] | — | 0.0e+00 | 11 | 24.9 |
| SCF E | residuum@cutensor | 1/1 | 3.24 [3.24, 3.24] | 1.32× | 0.0e+00 | 11 | 27.8 |
| MP2 correlation | emulated-eager@cutensor | 1/1 | 2.56 [2.56, 2.56] | 1.12× | 0.0e+00 | — | 24.9 |
| MP2 correlation | gemmul8-15@cutensor | 1/1 | 1.83 [1.83, 1.83] | 1.57× | 0.0e+00 | — | 29.2 |
| MP2 correlation | gemmul8-20@cutensor | 0/1，rc=[1] | — | — | — | — | — |
| MP2 correlation | native@cutensor | 1/1 | 2.87 [2.87, 2.87] | — | 0.0e+00 | — | 24.9 |
| MP2 correlation | residuum@cutensor | 1/1 | 1.87 [1.87, 1.87] | 1.53× | 0.0e+00 | — | 27.8 |

0_residuum@cutensor，第一轮的全部调用（含预热的那一遍）：

- 模数分布：17 模 16 次，18 模 482 次，19 模 682 次，20 模 123 次，21 模 146 次，22 模 256 次，23 模 104 次，24 模 13 次
- 修补过元素的调用：12 次
- 走原生：small problem 870 次，not provable 25 次
