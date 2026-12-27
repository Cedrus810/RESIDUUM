#pragma once
#include <cstdint>
#include <cuda_runtime.h>

namespace residuum::sm120 {

struct ModGemmConfig {
  int tile_m; // 32, 64, or 128
  int tile_n; // 32, 64, or 128
  int tile_k; // 64
  int stages; // 2 or 3
  int chunk;  // L6 safe chunk, positive multiple of tile_k
};

// Single-modulus INT8 MMA GEMM with exact chunked reduction (no split-K, no satfinite).
// Ap: M x K column-major int8 (centered residues in [-(p-1)/2, (p-1)/2])
// Bp: K x N column-major int8
// Rp: M x N column-major uint8 with leading dimension ldr >= M, canonical in [0, p)
// Returns 0 on success, non-zero on invalid args or CUDA launch error.
int modgemm(cudaStream_t s, const ModGemmConfig &cfg, uint32_t p, int64_t m,
            int64_t n, int64_t k, const int8_t *Ap, const int8_t *Bp,
            uint8_t *Rp, int64_t ldr);

// Benchmark-only variant with reduction disabled (writes low byte of int32 acc)
// to isolate reduction overhead in G1 measurements.
int modgemm_noreduce(cudaStream_t s, const ModGemmConfig &cfg, int64_t m,
                     int64_t n, int64_t k, const int8_t *Ap, const int8_t *Bp,
                     uint8_t *Rp, int64_t ldr);

// K-major A (RowMajor M x K) x K-major B (ColMajor K x N) -> ColMajor uint8 R:
// Uses 16-byte cp.async + ldmatrix.x4 for both A and B (zero byte transpose).
int modgemm_tn(cudaStream_t s, const ModGemmConfig &cfg, uint32_t p, int64_t m,
               int64_t n, int64_t k, const int8_t *Ap_rowmajor,
               const int8_t *Bp_colmajor, uint8_t *Rp, int64_t ldr);

// Multi-modulus 3D-grid batched TN GEMM: runs all `num_moduli` planes in one
// launch (eliminates per-modulus wave-tail quantization on 170 SMs).
// Uses the TMA kernel (256x128x128 blocks) when M > 128, K % 16 == 0 and the
// inputs are 16-byte aligned, else the cp.async kernel below; same bits.
// batch > 1: that many independent products per modulus. Plane z = l * batch + b of
// Ap, Bp and Rp is member b modulo moduli[l]; num_moduli * batch <= 65535.
int modgemm_tn_batched(cudaStream_t s, int num_moduli, const uint32_t *moduli,
                       const int *chunks, int64_t m, int64_t n, int64_t k,
                       const int8_t *Ap_all, const int8_t *Bp_all,
                       uint8_t *Rp_all, int64_t ldr, int batch = 1);

// The 128x128x64 cp.async kernel alone (fallback and test reference).
int modgemm_tn_batched_cpasync(cudaStream_t s, int num_moduli,
                               const uint32_t *moduli, const int *chunks,
                               int64_t m, int64_t n, int64_t k,
                               const int8_t *Ap_all, const int8_t *Bp_all,
                               uint8_t *Rp_all, int64_t ldr, int batch = 1);

} // namespace residuum::sm120
