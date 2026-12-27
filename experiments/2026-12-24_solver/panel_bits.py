#!/usr/bin/env python3
"""How many moduli would P*P need if K were cut into panels with scales of their own?
    panel_bits.py N BARRIER SQUARINGS
The contract: error <= u (|A||B|)_ij. Rounding A and B to q bits below the largest element of a
row (column) within a panel costs 2^-q sum_p (a_ip |B_pj|_1 + b_pj |A_ip|_1), first order.
q for all elements, and for all but 0.1 % of them (what outlier repair might take over)."""
import math
import sys

import numpy as np

n, barrier, squarings = int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3])
moduli = []
for m in range(256, 1, -1):
    if all(math.gcd(m, x) == 1 for x in moduli):
        moduli.append(m)
capacity = np.cumsum(np.log2(moduli))
x = -1.5 + 3.0 * np.arange(n) / (n - 1)
V = barrier * (x * x - 1) ** 2
P = np.zeros((n, n))
i = np.arange(n - 1)
P[i, i + 1] = 0.25 * np.minimum(1, np.exp(V[:-1] - V[1:]))
P[i + 1, i] = 0.25 * np.minimum(1, np.exp(V[1:] - V[:-1]))
P[np.arange(n), np.arange(n)] = 1 - P.sum(1)
cuts = (1, 2, 4, 8, 16, 32)
print(f"n={n} barrier={barrier:g}: moduli needed, every element / all but 0.1 %; {len(moduli)} "
      f"coprime moduli <= 256 exist, {capacity[-1]:.0f} bits; 24 have {capacity[23]:.0f}")
print("step " + "".join(f"{c:>4} panel{'s' if c > 1 else ' '}" for c in cuts))
for step in range(squarings):
    S = P @ P
    row = []
    for c in cuts:
        E, w = np.zeros((n, n)), n // c
        for p in range(0, n, w):
            A, B = P[:, p:p + w], P[p:p + w]
            E += np.outer(A.max(1), B.sum(0)) + np.outer(A.sum(1), B.max(0))
        with np.errstate(divide="ignore", invalid="ignore"):
            d = np.log2(E / S)[S > 0]
        k = d.size // 1000
        for v in (d.max(), np.partition(d, d.size - 1 - k)[d.size - 1 - k]):
            bits = 2 * (53 + v) + math.log2(w) + 1
            row.append(int(np.searchsorted(capacity, bits)) + 1 if bits < capacity[-1] else None)
    print(f"{step:>4} " + "".join(f"{'--' if a is None else a:>5}/{'--' if b is None else b:<5}"
                                 for a, b in zip(row[::2], row[1::2])))
    P = S
