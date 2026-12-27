#!/usr/bin/env python3
"""Why are P*P of a real network so hard to prove, and what would help?
    where_bits_go.py NETWORK SQUARINGS [every]
Moduli needed (first order, as in panel_bits.py) for: one scale; the same after A D, D^-1 B with a
power of two per inner index; the t largest elements of every row and column taken out, with and
without D. Then the share of elements that 24 moduli leave unproved in the best of them."""
import math
import sys

import numpy as np

path, squarings = sys.argv[1], int(sys.argv[2])
every = int(sys.argv[3]) if len(sys.argv) > 3 else 1
f = open(path)
n = int(f.readline())
for _ in range(n):
    f.readline()
M = np.zeros((n, n))
for line in f:
    i, j, k = line.split()
    M[int(i), int(j)] = float(k)
escape = M.sum(1)
M /= escape.max()
M[np.arange(n), np.arange(n)] = (escape.max() - escape) / escape.max()
P = np.eye(n)
for t in range(20, 0, -1):
    P = np.eye(n) + M @ P / t
P /= P.sum(1)[:, None]
moduli = []
for m in range(256, 1, -1):
    if all(math.gcd(m, x) == 1 for x in moduli):
        moduli.append(m)
capacity = np.cumsum(np.log2(moduli))
room = (capacity[23] - math.log2(n) - 1) / 2 - 53 # what 24 moduli leave for E / S


def demand(A, B, S, t):
    """log2 of E / S for every element; t elements removed per row of A and column of B."""
    a, b = A, B
    if t:
        a, b = A.copy(), B.copy()
        np.put_along_axis(a, np.argpartition(A, n - t, 1)[:, n - t:], 0, 1)
        np.put_along_axis(b, np.argpartition(B, n - t, 0)[n - t:], 0, 0)
    E = np.outer(a.max(1), B.sum(0)) + np.outer(A.sum(1), b.max(0)) if t else \
        np.outer(a.max(1), b.sum(0)) + np.outer(a.sum(1), b.max(0))
    with np.errstate(all="ignore"):
        return np.log2(E / S)[S > 0]


def show(d):
    bits = 2 * (53 + d.max()) + math.log2(n) + 1
    s = int(np.searchsorted(capacity, bits)) + 1 if bits < capacity[-1] else None
    return f"{s or '--':>4} {100 * np.mean(d > room):8.3f}%"


print("step   one scale        D              4 removed       4 removed, D    (moduli, unproved with 24)")
for step in range(squarings):
    S = P @ P
    if step % every == 0:
        with np.errstate(all="ignore"):
            # balance column k of A against row k of B
            D = np.exp2(np.round((np.log2(P.max(1)) - np.log2(P.max(0))) / 2))
        A, B = P * D, P / D[:, None]
        print(f"{step:>4} " + "  ".join(show(demand(x, y, S, t)) for x, y, t in ((P, P, 0), (A, B, 0), (P, P, 4), (A, B, 4))), flush=True)
    P = S / S.sum(1)[:, None]
