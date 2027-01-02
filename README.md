# RESIDUUM

**English** | [中文](README.zh-CN.md) | [日本語](README.ja.md)

Accelerating FP64 computation on consumer NVIDIA GPUs (work in progress). Version 0.0.0, unstable API. License: [MIT](LICENSE).

## RTX 5090 Benchmarks

### Matrix Multiplication · 12–24× Native FP64 with No Larger Error

With the default `NativeLevel` setting (Top-32 Cauchy–Schwarz sampling + single-pass scan), whose sampled error is no larger than that of native FP64 across all 12 benchmark points, **DGEMM is 12–24× as fast as native (16.3–24.4× on `uniform`/`normal`) and 42%–158% faster than cuBLAS emulation** ([data](experiments/2027-01-01_dgemm_p2/summary.md)). On `uniform` and `normal`, it is **18.0%–18.2% faster than GEMMul8 (15 moduli) at 4096 and 16.7% faster at 8192** with non-overlapping [p10, p90] intervals (+0.5%–0.8% at 2048).

ZGEMM still uses the stricter `NATIVE_COMPAT` contract ([figure](docs/figures/gemm_proved.png)). Against cuBLAS emulation it is faster in 11 of 12 cases; the only slower case is N = 8192, φ = 4, which is 5.8% slower.

![Effective FP64 throughput of DGEMM on RTX 5090. Top: error no larger than native. Bottom: 15 moduli on both sides](docs/figures/gemm.png)

Labels in the top row are speedups over native FP64. Hollow markers indicate that the largest error of 16384 sampled elements exceeds that of native FP64: with 15 moduli, only GEMMul8 exceeds it at φ = 2, and both libraries exceed it at φ = 4. In the top row RESIDUUM selects the moduli from the input.

[Data](experiments/2027-01-01_dgemm_p2/summary.md) · [`NATIVE_COMPAT` data](experiments/2026-12-23_opt_protocol/summary.md) · [PDF](docs/figures/gemm.pdf) · [SVG](docs/figures/gemm.svg)

### FP32 SGEMM · 1.8–2.2× Native FP32 via Fused 6×INT8

![FP32 SGEMM speedup and relative RMS error on RTX 5090: fused 6xINT8 vs native FP32 and single-pass TF32](docs/figures/fp32_gemm.png)

The fused 6×INT8 FP32 kernel (D3) reaches **1.78–2.15× native FP32** on large square matrices (2048³–8192³) and up to **2.26×** on medium-width shapes (e.g., 16384×1024×1024) with prepared weights, while achieving **280–550× lower relative RMS error than single-pass TF32** (5.4 × 10⁻⁷–1.1 × 10⁻⁶ vs. 2.7 × 10⁻⁴–3.1 × 10⁻⁴). Wide dynamic-range inputs are automatically routed back to native cuBLAS SGEMM.

[Data](experiments/2026-12-29_fp32_d3/summary.md) · [PDF](docs/figures/fp32_gemm.pdf) · [SVG](docs/figures/fp32_gemm.svg) · [Plot script](docs/figures/performance.py)

### STRATA FP32 Tail Kernels · Non-FFT 3-Stage Folded Hartley (`fold3`)

![STRATA FP32 tail kernel latency and relative FP64 RMS error across 96^3, 128^3, 192^3, and 256^3 grids on RTX 5090](experiments/2026-12-28_hartley_fold/tail_kernels.png)

Applying a 3rd spatial fold (about N/8) and frequency pairing (`m ↔ H−m`) with 6-warp load balancing (`hartley_fold3.cuh`, C++17 / NVRTC compatible, 0 register spill) cuts FMA count by 2.2–2.45× over the 2-stage folded kernel. On RTX 5090: **96³ in 12.7 µs** (2.78× cuBLAS, 1.86× cuFFT), **128³ in 23.7 µs** (3.12× cuBLAS, 1.53× cuFFT), **192³ in 76.0 µs** (3.92× cuBLAS, 1.39× cuFFT), and **256³ in 325.9 µs** (2.80× cuBLAS, 0.96× cuFFT), with the lowest relative FP64 RMS error (1.38 × 10⁻⁷–2.21 × 10⁻⁷) among all tested methods.

[Data](experiments/2026-12-28_hartley_fold/summary.md) · [PDF](experiments/2026-12-28_hartley_fold/tail_kernels.pdf) · [SVG](experiments/2026-12-28_hartley_fold/tail_kernels.svg) · [Plot script](experiments/2026-12-28_hartley_fold/figure.py)

### Direct Integrals · 1.8–2.3× Speedup from `df64` Under Identical Task Splitting

![Speedups from task splitting and df64 arithmetic across five B3LYP energy and gradient benchmarks](docs/figures/df64.png)

The left panel changes only task splitting for native FP64; the right panel keeps the splitting fixed and switches to `df64`. Timings cover B3LYP SCF and gradient calculations in gpu4pyscf. Energy differences across all five systems do not exceed **1.8 × 10⁻¹¹ Ha**. The 16-water system was measured twice; the others once each.

[Ablation data](experiments/2026-12-25_balance/summary.md) · [PDF](docs/figures/df64.pdf) · [SVG](docs/figures/df64.svg) · [Plot script](docs/figures/performance.py)

## Two Acceleration Methods

Native FP64 throughput on consumer GPUs is only about 1/64 of FP32. RESIDUUM re-encodes FP64 values so faster hardware units can do the work:

- **Residue Number System (RNS) on INT8 Tensor Cores**: Scale to integers, decompose into residues modulo a set of pairwise coprime moduli, multiply exactly per modulus, and reconstruct via the Chinese Remainder Theorem (CRT) with a single rounding step. Used for GEMM, with error bounds certified prior to execution.
- **Double-Float (`df64`) on FP32 Cores**: High/low float pair (~47–48 bits of significand). Used for workloads that do not map to GEMM. Conversion, add/sub, mul, and FMA have [offline absolute error bounds](docs/df64_bounds.md); full integral kernels are still validated against native FP64.

See [Positioning & Research Direction](docs/POSITIONING.md) for why we target consumer GPUs and how RESIDUUM relates to cuBLAS emulation and GEMMul8. See [Project Overview](docs/OVERVIEW.md) for methods, accuracy, and application cases.

## Current Capabilities

- **`dgemm`** (SM120, tested on RTX 5090): NN / NT / TN / TT, arbitrary `ld`, `α`/`β`, degenerate shapes.
- **`zgemm`**: Complex GEMM for all N / T / C combinations, with the same guarantees for both real and imaginary parts.
- **Optional Certified Error Bounds**: By default the error is estimated from samples to be no larger than that of native DGEMM; this is not a proof. `NATIVE_COMPAT` guarantees quantization error ≤ 2⁻⁵³·|A||B|. When a single scaling cannot certify the bound, RESIDUUM tries outlier splitting, element-wise repair, and K-dimension panel scaling ([ADR-0017](docs/adr/0017-scaled-panels.md)) in sequence; if still uncertified—or if inputs contain NaN/Inf—it automatically falls back to native cuBLAS. See [contracts](docs/contracts.md).
- **`df64` Header**: [df64.cuh](include/residuum/df64.cuh), providing add, mul, FMA, div, sqrt, rsqrt, and exp using FP32 instructions only.
- **Internal CPU Reference Library**: Fixed-point quantization, residue encoding, and exact CRT for bit-exact verification of GPU results.

## GEMM Performance Breakdown

RTX 5090, `NATIVE_COMPAT` contract, effective FP64 TFLOP/s (parentheses show speedup over cuBLAS 13.8.0 FP64 emulation):

| Distribution | 2048³ | 4096³ | 8192³ | 16384³ |
|---|---|---|---|---|
| uniform | 24.3 (+121%) | 32.2 (+73%) | 35.5 (+30%) | 41.1* |
| normal | 20.6 (+92%) | 27.4 (+51%) | 31.2 (+18%) | — |
| phi=2 (wide dynamic range) | 18.0 (+78%) | 25.0 (+51%) | 26.6 (+14%) | 28.0* |
| phi=4 (wider) | 13.3 (+45%) | 19.3 (+35%) | 24.2 (+25%) | — |

\* 16384³ was compared only against an earlier version of RESIDUUM ([record](experiments/2026-12-23_checklist/summary.md)), outside the [benchmark protocol](docs/bench_protocol.md), without concurrent cuBLAS emulation runs.

`zgemm` is 9%–143% faster than cuBLAS emulation, except 8192³ `phi=4` (−6%). Native FP64 is 1.5–1.7 TFLOP/s. See [measurement details](experiments/2026-12-23_opt_protocol/summary.md).

**Not faster than GEMMul8**: Across 12 `dgemm` points, 2 are roughly tied and GEMMul8 is 9%–36% faster on 10. This compares against GEMMul8's fastest configuration meeting the same error bound—a setting that can only be picked after knowing the error. GEMMul8 requires the caller to choose the number of moduli; RESIDUUM selects it automatically from the data with an *a priori* proof. See [errors on real matrices](experiments/2026-12-23_protocol/summary.md).

## Application Cases

| Case | Method | Native | RESIDUUM |
|---|---|---|---|
| gpu4pyscf DF-MP2, 16 water molecules | RNS via `LD_PRELOAD` interposer, zero code changes | 10.9 s | 3.3 s, energy agrees to 12 decimal places |
| LJ38 transition matrix repeated squaring, 4096×4096 | RNS | 4.87 s | 2.57 s, error < 1e-12 |
| gpu4pyscf 4-center direct integrals, B3LYP energy + gradient (5 systems) | `df64` (experimental code, not yet in library) | 1× | 1.8–2.3×, energy diff ≤ 1.8e-11 Ha |

The direct-integral speedup is measured with identical task splitting on both sides. Task splitting is an independent scheduling improvement that also benefits the native kernel (1.5–6.2×); combined, the total speedup is 2.8–13.5×. See [Project Overview](docs/OVERVIEW.md) for details.

## Calling from C

```c
#include <residuum/blas.h>
residuum_handle h;
residuum_create(&h, 0);
residuum_dgemm(h, RESIDUUM_OP_N, RESIDUUM_OP_N, m, n, k, &alpha, A, lda, B, ldb, &beta, C, ldc);
residuum_destroy(h);
```

`A`, `B`, `C` are column-major device pointers; calls return asynchronously. To build `libresiduum.so` (requires `third_party/cutlass`): `cmake -S . -B build/lib -DRESIDUUM_ENABLE_CUDA=ON -DCMAKE_BUILD_TYPE=Release && cmake --build build/lib --target residuum`.

When sharing the GPU with a desktop or other workloads: `residuum_set_budget(h, RESIDUUM_BUDGET_BACKGROUND)` keeps each kernel under ~16 ms with bit-identical results (2%–5% slower at 8192³).

Native FP64 is faster on small matrices (single square N < ~350, batched N < ~192). Loading measured tuning data enables automatic crossover: `residuum_load_tuning(h, "tools/autotune/data/rtx5090.txt")`.

Acceleration targets SM120 only. Other architectures compile and run, falling back to native cuBLAS.

Pre-built cuBLAS binaries can be accelerated without code changes via `LD_PRELOAD`; see [Interposer](docs/interpose.md).

CPU programs using CBLAS or Fortran BLAS are also supported; see [Host BLAS](docs/host_blas.md). Including PCIe transfer, RTX 5090 vs. 24-core Core Ultra 9 285K: 4096³ 137 → 27 ms, 8192³ 1071 → 123 ms (`uniform`).

## Local Reproduction

Requires CMake ≥ 3.26, Make, C11, C++20. Full tests also require GMP, GMPXX, and MPFR; the Python reference uses NumPy.

```sh
cmake --preset cpu-181
cmake --build --preset cpu-181
ctest --preset cpu-181 -L unit
python3 -B -m unittest discover -s tests/integer_oracle
```

Without GMP, MPFR, or Python, a minimal regression check is still available:

```sh
cmake -S . -B build/core -DRESIDUUM_ENABLE_ORACLE=OFF -DRESIDUUM_ENABLE_CUDA=OFF
cmake --build build/core
ctest --test-dir build/core -L core --output-on-failure
```

To build only the CPU reference library (no GMP, CUDA, or Python): `cmake -S . -B build/reference -DBUILD_TESTING=OFF && cmake --build build/reference`. Full verification via `python3 -B tools/golden/run_g0.py` additionally requires local NVCC.

GPU tests are currently built with scripts under `experiments/`; see [Code Map](docs/CODEMAP.md).

## Documentation

- [Contracts & Supported Domain](docs/contracts.md) · [LD_PRELOAD Interposer](docs/interpose.md) · [Status & Evidence](docs/STATUS.md) · [Code Map](docs/CODEMAP.md)
- [Design v0.2](RESIDUUM_design_v0.2.md) · [Original RFC v0.1](RESIDUUM_design.md) · [Layered Construction & Acceptance](docs/FOUNDATION.md) · [Compatibility & Verification](docs/adr/0005-long-term-infrastructure.md)
- Construction Plans: [A (M0–M1)](docs/plans/2026-12-16-residuum-construction-plan-A-m0-m1.md) · [B (M2–M6)](docs/plans/2026-12-16-residuum-construction-plan-B-m2-m6.md) · [C (Multi-Backend)](docs/plans/2026-12-16-residuum-construction-plan-C-fp64-backends.md)
- [CPU Reference Entry](src/arithmetic/reference/gemm_ref.h) · [Provenance](docs/PROVENANCE.md)
