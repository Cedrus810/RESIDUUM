| 算例 | 分布 | N | 旧 ms（模数） | 新 ms（模数） | 用时变化 | 新，分段 | 新计划 |
|---|---|---|---|---|---|---|---|
| dgemm | uniform | 2048 | 0.732（16） | 0.698（15） | -4.7% | scan 0.08→0.08 sync 0.01→0.01 bound 0.00→0.00 encode 0.12→0.11 modgemm 0.42→0.39 crt 0.09→0.09 |  group=15 outliers=0 repaired=0 |
| dgemm fixed s=16 | uniform | 2048 | 0.773（16） | 0.772（16） | 未分出 | scan 0.12→0.12 sync 0.02→0.02 bound 0.00→0.00 encode 0.12→0.12 modgemm 0.42→0.42 crt 0.09→0.09 | no contract |
| dgemm | normal | 2048 | 0.837（17） | 0.822（16） | -1.7% | scan 0.09→0.08 sync 0.01→0.01 bound 0.08→0.08 encode 0.13→0.12 modgemm 0.43→0.42 crt 0.10→0.09 |  group=16 outliers=0 repaired=0 |
| dgemm | phi=2 | 2048 | 0.996（20） | 0.936（19） | -6.0% | scan 0.09→0.09 sync 0.01→0.01 bound 0.08→0.08 encode 0.16→0.14 modgemm 0.52→0.49 crt 0.13→0.11 |  group=19 outliers=0 repaired=0 |
| dgemm | phi=4 | 2048 | 1.306（21） | 1.269（20） | -2.8% | scan 0.07→0.07 sync 0.01→0.01 bound 0.17→0.17 encode 0.19→0.17 modgemm 0.53→0.52 crt 0.33→0.31 |  group=20 outliers=4 repaired=0 |
| dgemm | uniform | 4096 | 4.207（16） | 4.188（16） | 未分出 | scan 0.26→0.26 sync 0.01→0.01 bound 0.00→0.00 encode 0.59→0.55 modgemm 2.98→2.99 crt 0.36→0.36 |  group=16 outliers=0 repaired=0 |
| dgemm fixed s=16 | uniform | 4096 | 4.653（16） | 4.655（16） | 未分出 | scan 0.44→0.44 sync 0.02→0.02 bound 0.00→0.00 encode 0.59→0.56 modgemm 3.22→3.25 crt 0.38→0.38 | no contract |
| dgemm | normal | 4096 | 4.960（17） | 4.954（17） | 未分出 | scan 0.26→0.26 sync 0.01→0.01 bound 0.48→0.48 encode 0.63→0.59 modgemm 3.18→3.20 crt 0.39→0.39 |  group=17 outliers=0 repaired=0 |
| dgemm | phi=2 | 4096 | 5.785（20） | 5.444（19） | -5.9% | scan 0.26→0.26 sync 0.01→0.01 bound 0.48→0.48 encode 0.71→0.64 modgemm 3.78→3.61 crt 0.54→0.43 |  group=19 outliers=0 repaired=0 |
| dgemm | phi=4 | 4096 | 7.341（21） | 7.038（20） | -4.1% | scan 0.25→0.25 sync 0.01→0.01 bound 0.86→0.87 encode 0.91→0.83 modgemm 3.97→3.79 crt 1.33→1.28 |  group=20 outliers=4 repaired=0 |
| dgemm | uniform | 8192 | 30.714（16） | 30.942（16） | 未分出 | scan 0.88→0.88 sync 0.01→0.01 bound 0.00→0.00 encode 3.63→3.65 modgemm 23.38→23.60 crt 2.78→2.78 | strassen group=16 outliers=0 repaired=0 |
| dgemm fixed s=16 | uniform | 8192 | 31.375（16） | 31.559（16） | 未分出 | scan 1.67→1.66 sync 0.02→0.02 bound 0.00→0.00 encode 2.41→2.23 modgemm 25.71→26.05 crt 1.58→1.60 | no contract |
| dgemm | normal | 8192 | 34.884（17） | 35.078（17） | 未分出 | scan 0.88→0.88 sync 0.01→0.01 bound 2.49→2.49 encode 3.84→3.86 modgemm 24.77→24.96 crt 2.85→2.85 | strassen group=17 outliers=0 repaired=0 |
| dgemm | phi=2 | 8192 | 42.761（21） | 41.186（20） | -3.7% | scan 0.88→0.88 sync 0.01→0.01 bound 2.49→2.51 encode 4.98→4.77 modgemm 30.84→29.54 crt 3.53→3.46 | strassen group=20 outliers=0 repaired=0 |
| dgemm | phi=4 | 8192 | 47.179（21） | 45.309（20） | -4.0% | scan 0.87→0.87 sync 0.01→0.01 bound 4.01→4.00 encode 3.62→3.33 modgemm 33.14→31.77 crt 5.51→5.36 |  group=20 outliers=4 repaired=0 |
| zgemm | uniform | 2048 | 1.660（17） | 1.649（17） | -0.7% | scan 0.15→0.15 sync 0.01→0.01 bound 0.00→0.00 encode 0.29→0.27 modgemm 0.85→0.86 crt 0.34→0.34 | 2M group=17 outliers=0 repaired=0 |
| zgemm | normal | 2048 | 2.146（18） | 2.112（18） | -1.6% | scan 0.15→0.15 sync 0.01→0.01 bound 0.30→0.30 encode 0.41→0.39 modgemm 0.92→0.93 crt 0.33→0.32 | 2M group=18 outliers=0 repaired=0 |
| zgemm | phi=2 | 2048 | 2.428（22） | 2.345（21） | -3.4% | scan 0.15→0.15 sync 0.01→0.01 bound 0.30→0.30 encode 0.47→0.43 modgemm 1.12→1.07 crt 0.36→0.36 | 2M group=21 outliers=0 repaired=0 |
| zgemm | phi=4 | 2048 | 4.169（21） | 4.017（20） | -3.6% | scan 0.15→0.15 sync 0.01→0.01 bound 0.64→0.64 encode 0.72→0.66 modgemm 1.96→1.90 crt 0.66→0.64 |  group=20 outliers=4 repaired=0 |
| zgemm | uniform | 4096 | 9.746（17） | 9.666（17） | 未分出 | scan 0.50→0.50 sync 0.01→0.01 bound 0.00→0.00 encode 1.25→1.16 modgemm 6.61→6.62 crt 1.37→1.37 | 2M group=17 outliers=0 repaired=0 |
| zgemm | normal | 4096 | 12.315（18） | 12.187（18） | -1.0% | scan 0.50→0.50 sync 0.01→0.01 bound 1.50→1.50 encode 1.85→1.73 modgemm 7.07→7.12 crt 1.38→1.32 | 2M group=18 outliers=0 repaired=0 |
| zgemm | phi=2 | 4096 | 14.371（22） | 13.796（21） | -4.0% | scan 0.49→0.50 sync 0.01→0.01 bound 1.50→1.50 encode 2.10→1.90 modgemm 8.76→8.40 crt 1.49→1.47 | 2M group=21 outliers=0 repaired=0 |
| zgemm | phi=4 | 4096 | 25.552（21） | 24.491（20） | -4.2% | scan 0.49→0.49 sync 0.01→0.01 bound 2.83→2.83 encode 3.12→2.85 modgemm 16.33→15.62 crt 2.76→2.68 |  group=20 outliers=4 repaired=0 |
| dgemm | uniform | 16384 | 214.348（16） | 214.112（16） | 未分出 | scan 3.62→3.62 sync 0.01→0.01 bound 0.00→0.00 encode 15.19→15.18 modgemm 184.73→184.59 crt 10.71→10.74 | strassen group=16 outliers=0 repaired=0 |
| dgemm | phi=2 | 16384 | 345.807（21） | 314.202（20） | -9.1% | scan 3.65→3.59 sync 0.01→0.01 bound 15.56→15.33 encode 13.47→20.17 modgemm 270.54→214.84 crt 9.67→22.75 | strassen group=10 outliers=0 repaired=0 |
| batched NN | uniform | 16 | 0.368（15） | 0.329（15） | -10.7% | scan 0.10→0.05 sync 0.01→0.01 bound 0.00→0.00 encode 0.01→0.01 modgemm 0.23→0.23 crt 0.01→0.01 |  group=15 outliers=0 repaired=0 |
| batched TN | uniform | 16 | 0.368（15） | 0.327（15） | -11.0% | scan 0.10→0.05 sync 0.01→0.01 bound 0.00→0.00 encode 0.01→0.01 modgemm 0.23→0.23 crt 0.01→0.01 |  group=15 outliers=0 repaired=0 |
| batched NN | uniform | 32 | 0.561（15） | 0.466（15） | -16.9% | scan 0.19→0.10 sync 0.01→0.01 bound 0.00→0.00 encode 0.02→0.02 modgemm 0.29→0.29 crt 0.04→0.04 |  group=15 outliers=0 repaired=0 |
| batched TN | uniform | 32 | 0.560（15） | 0.460（15） | -17.9% | scan 0.19→0.09 sync 0.01→0.01 bound 0.00→0.00 encode 0.02→0.02 modgemm 0.29→0.29 crt 0.04→0.04 |  group=15 outliers=0 repaired=0 |
| batched NN | uniform | 64 | 1.169（15） | 0.972（15） | -16.9% | scan 0.43→0.23 sync 0.01→0.01 bound 0.00→0.00 encode 0.11→0.11 modgemm 0.46→0.46 crt 0.15→0.15 |  group=15 outliers=0 repaired=0 |
| batched TN | uniform | 64 | 1.169（15） | 0.937（15） | -19.8% | scan 0.42→0.19 sync 0.01→0.01 bound 0.00→0.00 encode 0.11→0.11 modgemm 0.47→0.47 crt 0.15→0.15 |  group=15 outliers=0 repaired=0 |
| batched NN | uniform | 128 | 2.796（15） | 2.188（15） | -21.8% | scan 1.22→0.61 sync 0.01→0.01 bound 0.00→0.00 encode 0.51→0.51 modgemm 0.46→0.46 crt 0.59→0.59 |  group=15 outliers=0 repaired=0 |
| batched TN | uniform | 128 | 2.789（15） | 2.040（15） | -26.9% | scan 1.21→0.45 sync 0.01→0.01 bound 0.00→0.00 encode 0.51→0.52 modgemm 0.46→0.46 crt 0.59→0.59 |  group=15 outliers=0 repaired=0 |
| batched NN | uniform | 256 | 0.580（15） | 0.520（15） | -10.3% | scan 0.19→0.12 sync 0.01→0.01 bound 0.00→0.00 encode 0.11→0.12 modgemm 0.11→0.11 crt 0.15→0.15 |  group=15 outliers=0 repaired=0 |
| batched TN | uniform | 256 | 0.570（15） | 0.489（15） | -14.1% | scan 0.18→0.09 sync 0.01→0.01 bound 0.00→0.00 encode 0.12→0.12 modgemm 0.11→0.11 crt 0.15→0.15 |  group=15 outliers=0 repaired=0 |
| batched NN | uniform | 512 | 2.333（15） | 2.171（15） | -6.9% | scan 0.67→0.50 sync 0.01→0.01 bound 0.00→0.00 encode 0.52→0.52 modgemm 0.54→0.54 crt 0.59→0.59 |  group=15 outliers=0 repaired=0 |
| batched TN | uniform | 512 | 2.323（15） | 1.982（15） | -14.7% | scan 0.66→0.32 sync 0.01→0.01 bound 0.00→0.00 encode 0.52→0.52 modgemm 0.55→0.55 crt 0.58→0.58 |  group=15 outliers=0 repaired=0 |
| prepared | uniform | 4096 | 3.365（16） | 3.365（16） | 未分出 | scan 0.01→0.01 sync 0.01→0.01 bound 0.00→0.00 encode 0.00→0.00 modgemm 2.98→2.98 crt 0.36→0.36 |  group=16 outliers=0 repaired=0 |
| prepared | normal | 4096 | 4.082（17） | 3.594（17） | -12.0% | scan 0.01→0.01 sync 0.01→0.01 bound 0.49→0.00 encode 0.00→0.00 modgemm 3.19→3.18 crt 0.39→0.39 |  group=17 outliers=0 repaired=0 |
| prepared | phi=2 | 4096 | 4.784（20） | 4.049（19） | -15.4% | scan 0.01→0.01 sync 0.01→0.01 bound 0.49→0.00 encode 0.00→0.00 modgemm 3.74→3.59 crt 0.53→0.43 |  group=19 outliers=0 repaired=0 |

| M 分组 | N | ms，各轮 | 模乘 ms |
|---|---|---|---|
| 2 | 4096 | 4.202 / 4.183 | 3.001 / 2.986 |
| 2 | 8192 | 30.914 / 30.772 | 23.577 / 23.441 |
| 4 | 4096 | 4.198 / 4.185 | 2.997 / 2.987 |
| 4 | 8192 | 31.031 / 30.782 | 23.621 / 23.483 |
| 6 | 4096 | 4.201 / 4.188 | 3.001 / 2.989 |
| 6 | 8192 | 31.135 / 30.759 | 23.782 / 23.432 |
| 8 | 4096 | 4.199 / 4.186 | 3.002 / 2.987 |
| 8 | 8192 | 31.029 / 30.786 | 23.670 / 23.485 |
| 12 | 4096 | 4.200 / 4.194 | 3.000 / 2.994 |
| 12 | 8192 | 31.025 / 30.944 | 23.651 / 23.621 |
| 16 | 4096 | 4.199 / 4.194 | 2.996 / 2.994 |
| 16 | 8192 | 31.008 / 30.919 | 23.650 / 23.554 |

| 流水线 线程×列 | N | β | ms，中位数 [p10, p90] |
|---|---|---|---|
| 1x2048 | 4096 | 0 | 32.8868 [32.7392, 33.1207] |
| 1x2048 | 4096 | 1 | 44.6821 [44.3153, 44.9037] |
| 2x2048 | 4096 | 0 | 25.5787 [25.3059, 26.1534] |
| 2x2048 | 4096 | 1 | 34.2905 [33.1105, 35.2669] |
| 4x1024 | 4096 | 0 | 22.5520 [22.2525, 23.7808] |
| 4x1024 | 4096 | 1 | 27.4469 [26.0057, 29.5017] |
| 4x2048 | 4096 | 0 | 23.5076 [23.4173, 24.0429] |
| 4x2048 | 4096 | 1 | 31.0975 [29.5889, 32.5911] |
| 4x4096 | 4096 | 0 | 27.6729 [27.5514, 27.7294] |
| 4x4096 | 4096 | 1 | 34.8313 [34.7349, 34.9011] |
| 8x2048 | 4096 | 0 | 21.9612 [21.1195, 22.3088] |
| 8x2048 | 4096 | 1 | 30.0806 [29.7458, 30.6371] |
| off | 4096 | 0 | 27.5635 [27.4589, 27.6540] |
| off | 4096 | 1 | 34.7912 [34.7044, 34.8386] |
| 1x2048 | 8192 | 0 | 118.2165 [117.4602, 118.7938] |
| 1x2048 | 8192 | 1 | 163.1988 [161.7610, 164.1582] |
| 2x2048 | 8192 | 0 | 89.4648 [89.0338, 89.7614] |
| 2x2048 | 8192 | 1 | 114.0502 [113.7855, 116.4337] |
| 4x1024 | 8192 | 0 | 75.9135 [74.8488, 77.6734] |
| 4x1024 | 8192 | 1 | 98.0700 [96.2707, 98.3969] |
| 4x2048 | 8192 | 0 | 78.6951 [78.5519, 79.2914] |
| 4x2048 | 8192 | 1 | 97.4787 [95.3885, 99.1951] |
| 4x4096 | 8192 | 0 | 90.8257 [88.4558, 92.6386] |
| 4x4096 | 8192 | 1 | 101.7885 [99.9656, 102.4827] |
| 8x2048 | 8192 | 0 | 75.3291 [74.1507, 75.6006] |
| 8x2048 | 8192 | 1 | 88.1742 [87.8789, 88.7586] |
| off | 8192 | 0 | 121.8046 [121.4865, 122.0388] |
| off | 8192 | 1 | 150.6033 [150.1878, 150.9371] |
