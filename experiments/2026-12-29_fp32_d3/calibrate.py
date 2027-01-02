#!/usr/bin/env python3
"""Which cheap statistic of the operands tells when six INT8 products lose accuracy? CPU only.

peak(v) = |v|_inf / rms(v). The six products leave out
terms of about 2^-24 |a|_inf |b|_inf sqrt(K), and native errors go with |a|_2 |b|_2 = K rms(a) rms(b),
so what counts is peak(A) peak(B) / sqrt(K): t with the root mean square of the peaks of an operand,
which does not grow with the number of vectors, and top with the largest ones. Error: RMS over all
elements against FP64, of the six products over FP32 accumulation; and the same for the worst row.
The limits follow from the largest ratio that ADR-0018 accepts, 2.7.
"""
import multiprocessing as mp
import sys
import pathlib

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]/"2026-12-28_fp32_slices"))
import reference as r

M = 192


def draw(kind, m, k, rng):
    x = rng.standard_normal((m, k))
    if kind == "uniform":
        x = rng.uniform(-1, 1, (m, k))
    elif kind.startswith("phi"):
        x *= np.exp(float(kind[3:])*rng.standard_normal((m, k)))
    elif kind.startswith("sparse"):                        # this fraction is not zero
        x *= rng.random((m, k)) < float(kind[6:])
    elif kind.startswith("outlier"):                       # one element per vector, so many times larger
        x[np.arange(m), rng.integers(0, k, m)] *= float(kind[7:])
    elif kind == "one":                                    # a single bad vector among good ones
        x[7] *= np.exp(2*rng.standard_normal(k))
    elif kind == "rows":                                   # vectors of different size, no harm
        x *= np.exp(4*rng.standard_normal((m, 1)))
    return x.astype(np.float32)


def peak(x):
    big = np.abs(x).max(1).astype(np.float64)
    keep = big > 0
    p = big[keep]/np.sqrt((x[keep].astype(np.float64)**2).mean(1))
    return np.sqrt((p**2).mean()), p.max()


def one(job):
    kind, k, seed = job
    rng = np.random.default_rng([seed, k, len(kind), sum(map(ord, kind))])
    left, right = (kind.split("*") + [kind])[:2]
    a, b = draw(left, M, k, rng), draw(right, M, k, rng)
    exact = a.astype(np.float64) @ b.astype(np.float64).T
    scale = np.linalg.norm(a.astype(np.float64), axis=1)[:, None]*np.linalg.norm(b.astype(np.float64), axis=1)
    ours, _ = r.multiply(a, b.T, "6", 8)
    native = np.zeros_like(exact, dtype=np.float32)
    for h in range(k):                                     # exact product, sum rounded: an FMA
        native = (native + a[:, h, None].astype(np.float64)*b[:, h]).astype(np.float32)
    some = scale > 0
    error = lambda c: np.where(some, (c - exact)/np.where(some, scale, 1), 0)**2  # every element counts the same
    e, f, p, q = error(ours), error(native), peak(a), peak(b)
    row = np.sqrt(e.mean(1).max()/f.mean())                # against the usual native error
    return kind, k, p[0]*q[0]/np.sqrt(k), p[1]*q[1]/np.sqrt(k), np.sqrt(e.mean()/f.mean()), row


if __name__ == "__main__":
    kinds = ["uniform", "normal", "rows", "phi0.1", "phi0.25", "phi0.35", "phi0.5", "phi0.75", "phi1", "phi2", "sparse0.5",
             "sparse0.3", "sparse0.1", "sparse0.02", "outlier4", "outlier8", "outlier16", "outlier64", "normal*phi0.25",
             "normal*phi0.5", "normal*phi1", "uniform*phi1", "normal*sparse0.1", "normal*outlier16", "uniform*outlier64", "one", "one*normal", "one*uniform"]
    ks = (256, 512, 1024, 2048, 4096)
    with mp.Pool(20) as pool:
        rows = pool.map(one, [(x, k, s) for k in reversed(ks) for x in kinds for s in range(3)], chunksize=1)
    print("Each cell: t, top, error / native, worst row; the largest of 3 draws.\n\n| data | " + " | ".join(f"K={k}" for k in ks) + " |\n|" + "---|"*(len(ks) + 1))
    for x in kinds:
        print(f"| {x} | " + " | ".join(", ".join(f"{max(t[c] for t in rows if t[:2] == (x, k)):.2f}" for c in (2, 3, 4, 5)) for k in ks) + " |")
    print("\n| t up to | top up to | accepted | worst error | above 2.7 | worst row | refused below 2.7 |\n|---:|---:|---:|---:|---:|---:|---:|")
    for limit in (0.4, 0.5, 0.6, 0.7, 0.8, 1):
        for top in (1.5, 2, 3, np.inf):
            ok = lambda t: t[2] <= limit and t[3] <= top
            yes, no = [t for t in rows if ok(t)], [t for t in rows if not ok(t)]
            print(f"| {limit} | {top} | {len(yes)} of {len(rows)} | {max(t[4] for t in yes):.2f} | {sum(t[4] > 2.7 for t in yes)} | "
                  f"{max(t[5] for t in yes):.2f} | {sum(t[4] <= 2.7 for t in no)} |")
    # What chance alone does to harmless normal data: many vectors, short K.
    rng = np.random.default_rng(1)
    for k in (256, 512, 1024):
        top = [peak(rng.standard_normal((8192, k), dtype=np.float32)) for _ in range(40)]
        t, top = (max(x)**2/np.sqrt(k) for x in zip(*top))
        print(f"\nnormal, 8192 x {k}, 40 draws: t up to {t:.2f}, top up to {top:.2f}")
