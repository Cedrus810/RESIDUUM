"""Error of the INT8 schemes against native FP32: python3 sweep.py > sweep.csv

"hartley" stands in for STRATA's tail: an orthonormal real Fourier basis, highest frequency first, times
random data. The spline response that STRATA folds into its matrices is left out.
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import reference as ref

SIZE = 24                                        # rows and columns checked per case


def matrices(kind, k, gen):
    if kind == "uniform":
        a, x = (gen.uniform(-1, 1, s) for s in ((SIZE, k), (k, SIZE)))
    elif kind == "normal":
        a, x = (gen.normal(size=s) for s in ((SIZE, k), (k, SIZE)))
    elif kind.startswith("phi"):                 # magnitudes spread as exp(phi N(0,1))
        phi = float(kind[3:])
        a, x = (gen.uniform(-1, 1, s)*np.exp(phi*gen.normal(size=s)) for s in ((SIZE, k), (k, SIZE)))
    elif kind == "positive":
        a, x = (gen.uniform(0, 1, s) for s in ((SIZE, k), (k, SIZE)))
    else:                                        # hartley: fixed basis times random mesh data
        f = np.arange(k//2, k//2 - SIZE//2, -1)
        n = np.arange(k)
        phase = 2*np.pi*np.outer(np.r_[f, -f][:SIZE], n)/k
        a, x = (np.cos(phase) + np.sin(phase))/np.sqrt(k), gen.normal(size=(k, SIZE))
    return a.astype(np.float32), x.astype(np.float32)


def native(a, x):
    """Sequential FP32 FMA loop, as in a GEMM kernel without K splitting."""
    c = np.zeros((a.shape[0], x.shape[1]), np.float32)
    for k in range(a.shape[1]):                  # a double holds the 48-bit product; the sum rounds
        c = (np.outer(a[:, k].astype(np.float64), x[k].astype(np.float64)) + c).astype(np.float32)
    return c


def case(args):
    kind, k, seed = args
    a, x = matrices(kind, k, np.random.default_rng((seed, k)))
    r, s = ref.exact(a, x)
    full = np.array([[float(v) for v in row] for row in r])
    out = []
    for name, scheme, b, top in (("native", None, 0, 0), ("9 b8", "9", 8, 127), ("6 b8", "6", 8, 127),
                                 ("6 b7", "6", 7, 127), ("5 b7", "5", 7, 63)):
        c = native(a, x) if scheme is None else ref.multiply(a, x, scheme, b, top)[0]
        ratio, rel = ref.contract_ratio(c, r, s)
        rms = np.sqrt(np.mean((c.astype(float) - full)**2)/np.mean(full**2))
        out.append(f"{kind},{k},{seed},{name},{ratio.max():.4g},{np.median(ratio):.4g},"
                   f"{np.mean(ratio > 1):.4g},{rel.max():.4g},{rms:.4g}")
    return out


if __name__ == "__main__":
    jobs = [(kind, k, seed) for kind in "uniform normal positive phi1 phi2 phi4 hartley".split()
            for k in (16, 81, 96, 119, 128, 159, 192, 1024) for seed in range(3)]
    print("kind,K,seed,scheme,max_ratio,median_ratio,fraction_over,max_err_over_uS,rel_rms")
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 16) as pool:
        for lines in pool.map(case, jobs):
            print("\n".join(lines))
