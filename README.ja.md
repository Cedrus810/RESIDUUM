# RESIDUUM

[English](README.md) | [中文](README.zh-CN.md) | **日本語**

コンシューマー向け NVIDIA GPU 上で FP64 計算を高速化するライブラリ（開発中）。バージョン 0.0.0、API 未確定。ライセンス：[MIT](LICENSE)。

## RTX 5090 実測ベンチマーク

### 行列積 · ネイティブ以下の誤差で、ネイティブ FP64 の 12–24 倍

デフォルトの `NativeLevel` 設定（Top-32 Cauchy–Schwarz サンプリング＋単一パス走査）では、全 12 条件でサンプリング誤差がネイティブ FP64 以下となり、**DGEMM はネイティブの 12–24 倍（`uniform`/`normal` で 16.3–24.4 倍）、cuBLAS エミュレーションより 42%–158% 高速**です（[データ](experiments/2027-01-01_dgemm_p2/summary.md)）。`uniform`・`normal` では GEMMul8（法 15 個）に対して **4096 で 18.0%–18.2%、8192 で 16.7% 高速**（`[p10, p90]` 区間は完全に非重複、2048 で 0.5%–0.8% 高速）です。

ZGEMM は引き続き、より厳しい `NATIVE_COMPAT` 契約を使います（[図](docs/figures/gemm_proved.png)）。cuBLAS エミュレーションに対し、12 条件中 11 条件で高速であり、唯一遅い N = 8192・φ = 4 でも 5.8% の差にとどまります。

![RTX 5090 における DGEMM の実効 FP64 スループット。上段はネイティブ以下の誤差、下段は双方とも法 15 個](docs/figures/gemm.png)

上段の数字はネイティブ FP64 に対する倍率です。白抜きマーカーは、16384 要素のサンプルの最大誤差がネイティブ FP64 を超えた点です。法が 15 個の場合、φ = 2 では GEMMul8 のみが超え、φ = 4 では双方とも超えます。上段の RESIDUUM は入力から法（モジュラス）を自動選択します。

[データ](experiments/2027-01-01_dgemm_p2/summary.md) · [`NATIVE_COMPAT` データ](experiments/2026-12-23_opt_protocol/summary.md) · [PDF](docs/figures/gemm.pdf) · [SVG](docs/figures/gemm.svg)

### FP32 SGEMM · 融合 6×INT8 によりネイティブ FP32 の 1.8–2.2 倍

![RTX 5090 における FP32 SGEMM（融合 6×INT8 対ネイティブ FP32・単一パス TF32）の高速化率と相対 RMS 誤差](docs/figures/fp32_gemm.png)

融合 6×INT8 FP32 カーネル（D3）は、大規模正方行列（2048³–8192³）で**ネイティブ FP32 の 1.78–2.15 倍**、中幅形状（例：16384×1024×1024、重み事前パック）で最大 **2.26 倍**を達成し、単一パス TF32（2.7×10⁻⁴–3.1×10⁻⁴）と比べて **280–550 倍低い相対 RMS 誤差**（5.4×10⁻⁷–1.1×10⁻⁶）を維持します。広ダイナミックレンジの入力は自動的にネイティブ cuBLAS SGEMM へフォールバックします。

[データ](experiments/2026-12-29_fp32_d3/summary.md) · [PDF](docs/figures/fp32_gemm.pdf) · [SVG](docs/figures/fp32_gemm.svg) · [プロットスクリプト](docs/figures/performance.py)

### STRATA FP32 テールカーネル · non-FFT 3 段折りたたみ Hartley（`fold3`）

![RTX 5090 における 96³・128³・192³・256³ グリッドの STRATA FP32 テールカーネル実行時間と相対 FP64 RMS 誤差](experiments/2026-12-28_hartley_fold/tail_kernels.png)

N/8 に対する第 3 段空間折りたたみと周波数ペアリング（`m ↔ H−m`）、および 6-warp 負荷分散（`hartley_fold3.cuh`、C++17 / NVRTC 互換、レジスタスピル 0）により、2 段折りたたみ版から FMA 数を 2.2–2.45 倍削減しました。RTX 5090 実測：**96³ 12.7 µs**（cuBLAS 比 2.78×、cuFFT 比 1.86×）、**128³ 23.7 µs**（3.12× / 1.53×）、**192³ 76.0 µs**（3.92× / 1.39×）、**256³ 325.9 µs**（2.80× / 0.96×）。相対 FP64 RMS 誤差（1.38×10⁻⁷–2.21×10⁻⁷）は全手法中で最小です。

[データ](experiments/2026-12-28_hartley_fold/summary.md) · [PDF](experiments/2026-12-28_hartley_fold/tail_kernels.pdf) · [SVG](experiments/2026-12-28_hartley_fold/tail_kernels.svg) · [プロットスクリプト](experiments/2026-12-28_hartley_fold/figure.py)

### 直接積分 · 同一タスク分割のもとで `df64` により 1.8–2.3 倍高速化

![5 つの分子系における B3LYP エネルギー・勾配計算でのタスク分割と df64 演算それぞれの高速化率](docs/figures/df64.png)

左図はネイティブ FP64 のタスク分割のみを変更した結果、右図は分割を固定したまま `df64` 演算へ切り替えた結果です。計測対象は gpu4pyscf の B3LYP SCF および勾配計算です。5 系すべてでエネルギー差は **1.8 × 10⁻¹¹ Ha** 以内でした。水 16 分子は 2 回、その他は各 1 回計測しています。

[対照実験データ](experiments/2026-12-25_balance/summary.md) · [PDF](docs/figures/df64.pdf) · [SVG](docs/figures/df64.svg) · [プロットスクリプト](docs/figures/performance.py)

## 2 つの高速化手法

コンシューマー GPU のネイティブ FP64 性能は FP32 の約 1/64 にすぎません。RESIDUUM は FP64 値を別表現へ変換し、より高速な演算ユニットを活用します：

- **剰余数系（RNS）＋ INT8 Tensor Core**：整数へスケーリングし、互いに素な法に対する剰余へ分解して各法で厳密に乗算したのち、中国剰余定理（CRT）で復元して 1 回だけ丸めます。行列積に使用し、計算前に誤差上界を証明できます。
- **Double-Float（`df64`）＋ FP32 コア**：上位・下位の float ペア（仮数部約 47–48 bit）。行列積に落とし込めない計算向けです。変換・加減算・乗算・FMA には[オフライン絶対誤差上界](docs/df64_bounds.md)があり、積分カーネル全体はネイティブ FP64 との対照で検証しています。

コンシューマー GPU を対象とする理由や cuBLAS エミュレーション・GEMMul8 との関係は[プロジェクトの位置づけと研究方針](docs/POSITIONING.md)を、手法・精度・応用事例の詳細は[プロジェクト概要](docs/OVERVIEW.md)をご覧ください。

## 現在利用できる機能

- **`dgemm`**（SM120、RTX 5090 実測）：NN / NT / TN / TT、任意の `ld`、`α`/`β`、退化形状に対応。
- **`zgemm`**：複素行列積。N / T / C の全組み合わせに対応し、実部・虚部ともに同一の誤差保証を提供。
- **誤差保証（選択可）**：デフォルトでは、誤差がネイティブ DGEMM 以下であることをサンプルから推定します（証明ではありません）。`NATIVE_COMPAT` を選ぶと量子化誤差 ≤ 2⁻⁵³·|A||B| を保証します。単一スケーリングで証明できない場合、外れ値分離・要素単位補修・K 方向パネル分割（[ADR-0017](docs/adr/0017-scaled-panels.md)）を順に試行し、それでも不可または入力に NaN/Inf が含まれる場合は自動的にネイティブ cuBLAS へフォールバックします。定義は [contracts](docs/contracts.md) を参照。
- **`df64` ヘッダ**：[df64.cuh](include/residuum/df64.cuh)。加算・乗算・FMA・除算・平方根・逆平方根・指数関数をすべて FP32 命令で実装。
- **内部 CPU リファレンスライブラリ**：固定小数点量子化・剰余エンコード・厳密 CRT を備え、GPU 結果のビット単位照合に使用。

## 行列積の性能詳細

RTX 5090、`NATIVE_COMPAT` 契約、実効 FP64 TFLOP/s（括弧内は cuBLAS 13.8.0 FP64 エミュレーション比）：

| データ分布 | 2048³ | 4096³ | 8192³ | 16384³ |
|---|---|---|---|---|
| uniform | 24.3（+121%） | 32.2（+73%） | 35.5（+30%） | 41.1* |
| normal | 20.6（+92%） | 27.4（+51%） | 31.2（+18%） | 未計測 |
| phi=2（広ダイナミックレンジ） | 18.0（+78%） | 25.0（+51%） | 26.6（+14%） | 28.0* |
| phi=4（さらに広範囲） | 13.3（+45%） | 19.3（+35%） | 24.2（+25%） | 未計測 |

\* 16384³ は旧バージョンの自前実装との比較のみ（[記録](experiments/2026-12-23_checklist/summary.md)）で、[ベンチマーク手順](docs/bench_protocol.md)には準拠しておらず、cuBLAS エミュレーションとの同時計測は行っていません。

`zgemm` は cuBLAS エミュレーション比で 9%–143% 高速、8192³ `phi=4` のみ 6% 低速です。ネイティブ FP64 は 1.5–1.7 TFLOP/s です。計測方法と生データは[記録](experiments/2026-12-23_opt_protocol/summary.md)を参照してください。

**GEMMul8 より速くはありません**：`dgemm` 12 点のうち 2 点はほぼ同等、10 点では GEMMul8 の方が 9%–36% 短時間です。これは同一の誤差上界を満たす最速設定との比較ですが、その設定は誤差を事後に知って初めて選べます。GEMMul8 は呼び出し側が法の個数を指定するのに対し、RESIDUUM はデータから自動選択し事前証明を与えます。詳細は[実データ行列での誤差](experiments/2026-12-23_protocol/summary.md)を参照してください。

## 応用事例

| 事例 | 手法 | ネイティブ | RESIDUUM |
|---|---|---|---|
| gpu4pyscf DF-MP2、水 16 分子 | RNS、`LD_PRELOAD` インターポーザ（コード変更なし） | 10.9 s | 3.3 s、エネルギーは小数点以下 12 桁一致 |
| LJ38 遷移行列の反復二乗、4096 次 | RNS | 4.87 s | 2.57 s、誤差 1e-12 未満 |
| gpu4pyscf 4 中心直接積分、5 系の B3LYP エネルギー＋勾配 | `df64`（実験コード、ライブラリ未収録） | 1× | 1.8–2.3 倍、エネルギー差 ≤ 1.8e-11 Ha |

直接積分の倍率は両者とも同じタスク分割を適用した条件での比較です。タスク分割自体はネイティブカーネルにも効く独立したスケジューリング改善（1.5–6.2 倍）であり、両方合わせると 2.8–13.5 倍になります。詳細は[プロジェクト概要](docs/OVERVIEW.md)を参照してください。

## C からの呼び出し

```c
#include <residuum/blas.h>
residuum_handle h;
residuum_create(&h, 0);
residuum_dgemm(h, RESIDUUM_OP_N, RESIDUUM_OP_N, m, n, k, &alpha, A, lda, B, ldb, &beta, C, ldc);
residuum_destroy(h);
```

`A`, `B`, `C` は列優先のデバイスポインタで、非同期に返ります。`libresiduum.so` のビルド（`third_party/cutlass` が必要）：`cmake -S . -B build/lib -DRESIDUUM_ENABLE_CUDA=ON -DCMAKE_BUILD_TYPE=Release && cmake --build build/lib --target residuum`。

デスクトップ描画や他ジョブと GPU を共有する場合は `residuum_set_budget(h, RESIDUUM_BUDGET_BACKGROUND)` を設定すると、各カーネルを約 16 ms 未満に抑えつつビット単位で同一の結果を得られます（8192³ で 2%–5% 低速化）。

小規模行列ではネイティブ FP64 の方が高速です（単一正方行列 N < 約 350、バッチ N < 約 192）。実測チューニングデータを読み込むと自動で切り替わります：`residuum_load_tuning(h, "tools/autotune/data/rtx5090.txt")`。

高速化対象は SM120 のみです。他アーキテクチャでもビルド・呼び出し可能ですが、すべてネイティブ cuBLAS へフォールバックします。

既存の cuBLAS バイナリはコード変更なしで `LD_PRELOAD` 経由で接続できます。詳細は[インターポーザ](docs/interpose.md)を参照してください。

CBLAS / Fortran BLAS を使う CPU プログラムにも対応しています（[CPU 側からの接続](docs/host_blas.md)）。転送時間込みで RTX 5090 対 24 コア Core Ultra 9 285K は、4096³ で 137 → 27 ms、8192³ で 1071 → 123 ms（`uniform`）です。

## ローカル再現手順

CMake ≥ 3.26、Make、C11、C++20 が必要です。テスト全体には GMP、GMPXX、MPFR が追加で必要で、Python リファレンスは NumPy を使用します。

```sh
cmake --preset cpu-181
cmake --build --preset cpu-181
ctest --preset cpu-181 -L unit
python3 -B -m unittest discover -s tests/integer_oracle
```

GMP・MPFR・Python がない環境でも最小限の回帰テストは実行できます：

```sh
cmake -S . -B build/core -DRESIDUUM_ENABLE_ORACLE=OFF -DRESIDUUM_ENABLE_CUDA=OFF
cmake --build build/core
ctest --test-dir build/core -L core --output-on-failure
```

CPU リファレンスライブラリのみのビルド（GMP・CUDA・Python 不要）：`cmake -S . -B build/reference -DBUILD_TESTING=OFF && cmake --build build/reference`。全体検証 `python3 -B tools/golden/run_g0.py` にはローカル NVCC が必要です。

GPU テストは現在 `experiments/` 配下のスクリプトでビルドしています。詳細は[コード入口](docs/CODEMAP.md)を参照してください。

## ドキュメント

- [契約と対応範囲](docs/contracts.md) · [LD_PRELOAD インターポーザ](docs/interpose.md) · [進捗と根拠](docs/STATUS.md) · [コード入口](docs/CODEMAP.md)
- [設計書 v0.2](RESIDUUM_design_v0.2.md) · [初期 RFC v0.1](RESIDUUM_design.md) · [階層構築と受入基準](docs/FOUNDATION.md) · [互換境界と変更検証](docs/adr/0005-long-term-infrastructure.md)
- 構築計画：[A（M0–M1）](docs/plans/2026-12-16-residuum-construction-plan-A-m0-m1.md) · [B（M2–M6）](docs/plans/2026-12-16-residuum-construction-plan-B-m2-m6.md) · [C（マルチバックエンド）](docs/plans/2026-12-16-residuum-construction-plan-C-fp64-backends.md)
- [CPU リファレンス入口](src/arithmetic/reference/gemm_ref.h) · [出典記録](docs/PROVENANCE.md)
