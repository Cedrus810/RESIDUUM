"""FP32 matrix product from INT8 slices, CPU reference. All products and sums are exact integers.

A = D_A (A0 + t A1 + t^2 A2) + E_A with t = 2^-b, rows of A and columns of B scaled by powers of two.
Every partial sum is an exact int64; the merged integer is rounded to FP32 once.
"""
from fractions import Fraction

import numpy as np

SCHEMES = {
    "9": [(i, j) for i in range(3) for j in range(3)],
    "6": [(i, j) for i in range(3) for j in range(3) if i + j <= 2],
}


def slices(x, axis, b, count=3, top=127):
    """Balanced digits, leading first, and the exponent of the leading digit's unit.

    One power of two per line along the summation axis. The scaled line is rounded once to an integer
    and split with carries, so the lower digits lie in [-2^(b-1), 2^(b-1)-1] and +128 cannot occur.
    """
    x = np.asarray(x, dtype=np.float64)          # exact for FP32 input
    half = 2**(b - 1)
    low = sum((half - 1)*2**(b*k) for k in range(count - 1))
    most = top*2**(b*(count - 1)) + low          # largest integer whose leading digit is top
    big = np.abs(x).max(axis=axis, keepdims=True)
    scale = np.where(big > 0, np.frexp(np.where(big > 0, big, 1.)/most)[1], 0)
    n = np.rint(np.ldexp(x, -scale)).astype(np.int64)
    digits = []
    for _ in range(count - 1):
        d = (n + half) % 2**b - half
        digits.append(d)
        n = (n - d) >> b
    digits.append(n)
    assert abs(n).max(initial=0) <= top + 1
    return digits[::-1], scale + b*(count - 1)


def multiply(a, x, scheme="9", b=8, top=127):
    """a (M,K) times x (K,N) in FP32. Returns the product and the largest partial sum."""
    da, ea = slices(a, 1, b, top=top)
    db, eb = slices(x, 0, b, top=top)
    peak = 0
    if scheme == "5":
        # P01 + P10 = (A0+A1)(B0+B1) - P00 - P11. Both sums must be INT8.
        sa, sb = da[0] + da[1], db[0] + db[1]
        if max(abs(sa).max(), abs(sb).max()) > 127:
            raise OverflowError("digit sum leaves INT8")
        p00, p11 = da[0] @ db[0], da[1] @ db[1]
        mixed = sa @ sb
        p02, p20 = da[0] @ db[2], da[2] @ db[0]
        peak = max(abs(p).max() for p in (p00, p11, mixed, p02, p20))
        levels = [p00, mixed - p00 - p11, p02 + p20 + p11]
    else:
        levels = [0]*5
        for i, j in SCHEMES[scheme]:
            p = da[i] @ db[j]
            peak = max(peak, abs(p).max())
            levels[i + j] = levels[i + j] + p
        levels = levels[:3] if scheme == "6" else levels
    if peak > 2**31 - 1:
        raise OverflowError("INT32 accumulator")
    total = 0
    for p in levels:                             # below 2^63 for K up to 2^17 and b = 8
        total = total*2**b + p
    shift = ea + eb - b*(len(levels) - 1)
    # int64 -> FP32 rounds once; the power of two is exact unless the result is subnormal.
    return np.ldexp(total.astype(np.float32), shift), int(peak)


def exact(a, x):
    """Exact product and |a||x| of FP32 arrays, as fractions."""
    a, x = np.asarray(a, np.float32), np.asarray(x, np.float32)
    r = np.empty((a.shape[0], x.shape[1]), dtype=object)
    s = np.empty_like(r)
    for i in range(a.shape[0]):
        row = [Fraction(float(v)) for v in a[i]]
        for j in range(x.shape[1]):
            t = [p*Fraction(float(v)) for p, v in zip(row, x[:, j])]
            r[i, j], s[i, j] = sum(t), sum(map(abs, t))
    return r, s


def contract_ratio(c, r, s):
    """|C-R| / (u S + ulp(R)/2) and |C-R|/(u S), u = 2^-24. At most one passes the strict bound."""
    u = Fraction(1, 2**24)
    ratio, rel = np.zeros(c.shape), np.zeros(c.shape)
    for k in np.ndindex(c.shape):
        err = abs(Fraction(float(c[k])) - r[k])
        if s[k] == 0:
            ratio[k] = rel[k] = 0 if err == 0 else np.inf
            continue
        t = np.float32(float(r[k]))
        half = Fraction(float(np.spacing(abs(t))))/2
        ratio[k], rel[k] = float(err/(u*s[k] + half)), float(err/(u*s[k]))
    return ratio, rel
