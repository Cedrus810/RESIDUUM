// Rys roots and weights in residuum::df64, for the K kernels made by gen_rys_k_df64.py.
// Same intervals and tables as gpu4pyscf's rys_roots.cu. One root: Taylor series below 2.5, the
// table (which upstream has but does not use for one root) up to 40.
// Coefficients are const, not constexpr: see the note in df64.cuh.
#pragma once
#include <residuum/df64.cuh>
#include "gvhf-rys/rys_roots.cuh"
#include "boys_taylor.inc"

namespace rysdf {
using residuum::df64;

__device__ __forceinline__ df64 table(const double *c, int it, df64 u, df64 u2) {
    df64 c0(c[it + DEGREE * INTERVALS]), c1(c[it + (DEGREE - 1) * INTERVALS]);
#pragma unroll
    for (int n = DEGREE - 2; n > 0; n -= 2) {
        df64 c2 = df64(c[it + n * INTERVALS]) - c1;
        df64 c3 = residuum::fma(c1, u2, c0);
        c1 = residuum::fma(c3, u2, c2);
        c0 = df64(c[it + (n - 1) * INTERVALS]) - c3;
    }
    return residuum::fma(c1, u, c0); // DEGREE is odd
}

// F0 and, if ROOT, F1/F0 for x < 2.5. F1 = -F0'.
__device__ __forceinline__ void boys_small(bool ROOT, df64 x, df64 &f0, df64 &root) {
    const df64 u = x - df64{1.25f, 0.0f};
    float p = 0.0f, d = 0.0f; // value and derivative by Horner's rule
#define STEP(k, c) d = __fmaf_rn(d, u.hi, p); p = __fmaf_rn(p, u.hi, c);
    BOYS_F(STEP)
#undef STEP
    df64 P{p, 0.0f}, Q{d, 0.0f};
#define PAIR(a, b) df64{a, b}
#define STEP(k, c) if (ROOT) Q = residuum::fma(Q, u, P); P = residuum::fma(P, u, PAIR c);
    BOYS_DF(STEP)
#undef STEP
#undef PAIR
    f0 = P;
    if (ROOT) root = -Q / P;
}

// NR and ROOT are constants in the unrolled kernels, and folded.
__device__ __forceinline__ void rys_roots(int NR, bool ROOT, df64 x, df64 *rw, int block_size, int rt_id, int stride) {
    df64 *r = rw, *w = rw + block_size;
    const int step = block_size * 2;
    if (NR == 1 && x.hi < 2.5f) {
        df64 f0, root;
        boys_small(ROOT, x, f0, root);
        w[0] = f0;
        if (ROOT) r[0] = root;
        return;
    }
    const int off = NR * (NR - 1) / 2;
    if (NR > 1 && x.hi < 3.e-7f) {
        for (int i = rt_id; i < NR; i += stride) {
            r[i * step] = residuum::fma(df64(ROOT_SMALLX_R1[off + i]), x, df64(ROOT_SMALLX_R0[off + i]));
            w[i * step] = residuum::fma(df64(ROOT_SMALLX_W1[off + i]), x, df64(ROOT_SMALLX_W0[off + i]));
        }
        return;
    }
    if (x.hi > float(35 + NR * 5)) {
        const df64 y = residuum::rsqrt(x), y2 = y * y;
        const df64 t = y * df64{8.86226952075958251953e-01f, -2.66232001362603706987e-08f}; // sqrt(pi/4)
        for (int i = rt_id; i < NR; i += stride) {
            if (ROOT) r[i * step] = df64(ROOT_LARGEX_R_DATA[off + i]) * y2;
            w[i * step] = df64(ROOT_LARGEX_W_DATA[off + i]) * t;
        }
        return;
    }
    const double *data = ROOT_RW_DATA + DEGREE1 * INTERVALS * NR * (NR - 1);
    const int it = int(x.hi * 0.4f);
    const df64 u = residuum::fma(x - df64{float(it) * 2.5f, 0.0f},
                                 df64{8.00000011920928955078e-01f, -1.19209289550781250000e-08f},
                                 df64{-1.0f, 0.0f});
    const df64 u2 = df64{2.0f * u.hi, 2.0f * u.lo};
    for (int i = ROOT ? rt_id : 1; i < NR * 2; i += stride)
        rw[i * block_size] = table(data + i * DEGREE1 * INTERVALS, it, u, u2);
}

// rys_roots_for_k of gpu4pyscf. NR: number of roots without range separation.
__device__ __forceinline__ void rys_roots_for_k(int NR, bool ROOT, df64 theta, df64 rr, df64 *rw, double omega,
                                                double lr_factor, double sr_factor) {
    const int block_size = blockDim.x, stride = blockDim.y, rt_id = threadIdx.y;
    const df64 x = theta * rr;
    if (omega == 0) {
        rys_roots(NR, ROOT, x, rw, block_size, rt_id, stride);
        if (lr_factor != 1) {
            if (stride != 1) __syncthreads();
            const df64 f(lr_factor);
            for (int i = rt_id; i < NR; i += stride)
                rw[(i * 2 + 1) * block_size] = rw[(i * 2 + 1) * block_size] * f;
        }
        return;
    }
    const df64 o2(omega * omega);
    const df64 fac = o2 / (o2 + theta), root_fac = residuum::sqrt(fac);
    if (sr_factor == 0) {
        rys_roots(NR, ROOT, fac * x, rw, block_size, rt_id, stride);
        if (stride != 1) __syncthreads();
        const df64 f = root_fac * df64(lr_factor);
        for (int i = rt_id; i < NR; i += stride) {
            if (ROOT) rw[i * 2 * block_size] = rw[i * 2 * block_size] * fac;
            rw[(i * 2 + 1) * block_size] = rw[(i * 2 + 1) * block_size] * f;
        }
        return;
    }
    df64 *rw1 = rw + NR * 2 * block_size;
    rys_roots(NR, ROOT, x, rw, block_size, rt_id, stride);
    rys_roots(NR, ROOT, fac * x, rw1, block_size, rt_id, stride);
    if (stride != 1) __syncthreads();
    const df64 f = root_fac * df64(lr_factor - sr_factor), s(sr_factor);
    for (int i = rt_id; i < NR; i += stride) {
        if (ROOT) rw1[i * 2 * block_size] = rw1[i * 2 * block_size] * fac;
        rw1[(i * 2 + 1) * block_size] = rw1[(i * 2 + 1) * block_size] * f;
        rw[(i * 2 + 1) * block_size] = rw[(i * 2 + 1) * block_size] * s;
    }
}
} // namespace rysdf
