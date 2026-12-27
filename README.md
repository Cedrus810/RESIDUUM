# RESIDUUM

**English** | [中文](README.zh-CN.md) | [日本語](README.ja.md)

Accelerating FP64 computation on consumer NVIDIA GPUs (work in progress). Version 0.0.0, unstable API. License: [MIT](LICENSE).

## RTX 5090 Benchmarks

### Matrix Multiplication · Faster than cuBLAS FP64 Emulation in 23 of 24 Cases

Under the default accuracy contract, **DGEMM throughput is 14%–121% higher than cuBLAS FP64 emulation**. ZGEMM is faster in 11 of 12 cases; the only slower case is N = 8192, φ = 4, which is 5.8% slower.

![Effective FP64 throughput of DGEMM and ZGEMM on RTX 5090 across four input distributions](docs/figures/gemm.png)

Hollow markers indicate sampled errors exceeding this project's threshold. For GEMMul8, the fastest configuration meeting the threshold *a posteriori* is shown; the two missing points have no qualifying configuration. RESIDUUM automatically selects moduli from the input and certifies the quantization error before computation.

[GEMM data](experiments/2026-12-23_opt_protocol/summary.md) · [PDF](docs/figures/gemm.pdf) · [SVG](docs/figures/gemm.svg)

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
- **Certified Error Bounds**: The default contract guarantees quantization error ≤ 2⁻⁵³·|A||B|. When a single scaling cannot certify the bound, RESIDUUM tries outlier splitting, element-wise repair, and K-dimension panel scaling ([ADR-0017](docs/adr/0017-scaled-panels.md)) in sequence; if still uncertified—or if inputs contain NaN/Inf—it automatically falls back to native cuBLAS. See [contracts](docs/contracts.md).
- **`df64` Header**: [df64.cuh](include/residuum/df64.cuh), providing add, mul, FMA, div, sqrt, rsqrt, and exp using FP32 instructions only.
- **Internal CPU Reference Library**: Fixed-point quantization, residue encoding, and exact CRT for bit-exact verification of GPU results.

## GEMM Performance Breakdown

RTX 5090, default contract, effective FP64 TFLOP/s (parentheses show speedup over cuBLAS 13.8.0 FP64 emulation):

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
