#!/usr/bin/env python3
"""A kinetic transition network from a PATHSAMPLE database (min.data, ts.data, min.A, min.B) as
input for `solver network`.
    network.py DIR N KT ORDER OUT
N minima: those on the way from A to B over the lowest saddles, then always the one behind the
lowest saddle next (Prim). Saddles are compared by their harmonic free energy at kT.
Rates: harmonic transition state theory as in PATHSAMPLE and PyGT,
    k = h_min / (2 pi h_ts) exp((S_min - S_ts) / 2) exp(-(E_ts - E_min) / kT)
with S the log product of the Hessian eigenvalues and h the order of the point group.
ORDER of the states: file (as numbered in the database), energy, basin (states that
are joined by low saddles next to each other).
OUT: n; weights of A (Boltzmann) and members of B; n lines 'weight member'; then 'i j k_ij'."""
import heapq
import math
import sys

import numpy as np

path, n, kt, order, out = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), sys.argv[4], sys.argv[5]
E, S, h = np.loadtxt(path + "/min.data", usecols=(0, 1, 2)).T
Et, St, ht, a, b = np.loadtxt(path + "/ts.data", usecols=(0, 1, 2, 3, 4)).T
a, b = a.astype(int) - 1, b.astype(int) - 1
state = lambda x: [int(v) - 1 for v in open(f"{path}/min.{x}").read().split()[1:]]
A, B = state("A"), state("B")
G = Et + kt * (St / 2 + np.log(ht)) # free energies of the saddles
next_to = [[] for _ in E]
for t in np.flatnonzero(a != b):
    next_to[a[t]].append((G[t], b[t]))
    next_to[b[t]].append((G[t], a[t]))


def grow(start, stop):
    """States in the order in which the lowest saddle reaches them, and where from."""
    came, order, heap = {}, [], [(-math.inf, v, v) for v in start]
    while heap and not stop(order):
        g, v, u = heapq.heappop(heap)
        if v in came:
            continue
        came[v] = (u, g)
        order.append(v)
        for g, x in next_to[v]:
            if x not in came:
                heapq.heappush(heap, (g, x, v))
    return came, order


came, order_ab = grow([A[0]], lambda o: o and o[-1] in B)
if order_ab[-1] not in B:
    sys.exit("A and B are not connected")
route, highest = [order_ab[-1]], -math.inf
while route[-1] != A[0]:
    u, g = came[route[-1]]
    highest = max(highest, g)
    route.append(u)
_, chosen = grow(route, lambda o: len(o) == n)
seen = set(chosen)
if len(chosen) < n:
    sys.exit(f"only {len(chosen)} minima are connected")
A, B = [v for v in A if v in seen], [v for v in B if v in seen]
if order == "file":
    chosen.sort()
elif order == "energy":
    chosen.sort(key=lambda v: E[v])
elif order == "basin": # single-linkage tree over the saddles: states of one basin are neighbours
    group = {v: [v] for v in chosen}
    for t in np.argsort(G):
        if a[t] in seen and b[t] in seen and group[a[t]] is not group[b[t]]:
            x, y = group[a[t]], group[b[t]]
            x, y = (x, y) if len(x) >= len(y) else (y, x)
            x.extend(y)
            for v in y:
                group[v] = x
    chosen = group[chosen[0]]
else:
    sys.exit("ORDER: file, energy or basin")
at = {v: i for i, v in enumerate(chosen)}
rates = {}
for t in np.flatnonzero(a != b):
    if a[t] in at and b[t] in at:
        for i, j in ((a[t], b[t]), (b[t], a[t])):
            k = h[i] / (2 * math.pi * ht[t]) * math.exp((S[i] - St[t]) / 2 - (Et[t] - E[i]) / kt)
            rates[at[i], at[j]] = rates.get((at[i], at[j]), 0.0) + k
F = E[chosen] / kt + S[chosen] / 2 + np.log(h[chosen])
weight = np.zeros(n)
wa = [at[v] for v in A]
weight[wa] = np.exp(-(F[wa] - F[wa].min()))
weight /= weight.sum()
in_b = np.zeros(n, int)
in_b[[at[v] for v in B]] = 1
with open(out, "w") as f:
    print(n, file=f)
    for w, m in zip(weight, in_b):
        print(repr(float(w)), m, file=f)
    for (i, j), k in rates.items():
        print(i, j, repr(float(k)), file=f)
k = np.array(list(rates.values()))
FA = min(E[v] + kt * (S[v] / 2 + math.log(h[v])) for v in A)
escape = np.zeros(n)
np.add.at(escape, [i for i, _ in rates], k)
print(f"{path.split('/')[-1]}: {n} minima, {len(k) // 2} edges, A {len(A)}, B {len(B)}, kT {kt}, order {order}; "
      f"way from A to B: {len(route)} minima, rate over its highest saddle {math.exp((FA - highest) / kt) / (2 * math.pi):.1e}; "
      f"rates {k.min():.1e} to {k.max():.1e}, fastest escape {escape.max():.1e}; F(B) - F(A) = "
      f"{F[in_b > 0].min() - F[wa].min():.1f} kT")
