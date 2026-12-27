"""Contractions through cuTENSOR, for the interposer. Needs CuPy with cuTENSOR 2:
    [LD_PRELOAD=libresiduum_interpose.so RESIDUUM_INTERPOSE=1 RESIDUUM_INTERPOSE_LOG=F] \\
        python tests/interpose/tensor_client.py [F]
Every result is compared with NumPy, within the error bound of a native product. With F the log
must show which contractions were taken over."""
import json
import sys

import cupy
import numpy as np
from cupyx import cutensor

rng = np.random.default_rng(5)


def data(shape, dtype, gaps):
    x = rng.standard_normal([n + 2 * g for n, g in zip(shape, gaps)]) * np.exp(2 * rng.standard_normal([n + 2 * g for n, g in zip(shape, gaps)]))
    if np.dtype(dtype).kind == "c":
        x = x + 1j * rng.standard_normal(x.shape)
    return cupy.asarray(x.astype(dtype))[tuple(slice(0, n) for n in shape)]


def run(pattern, sizes, alpha=1.0, beta=0.0, dtype="f8", gaps=()):
    ab, c = pattern.split("->")
    a, b = ab.split(",")
    x, y, z = (data([sizes[i] for i in s], dtype, [s + str(j) in gaps for j in range(len(s))]) for s in (a, b, c))
    old = z.get()
    ref = lambda f: np.einsum(pattern, f(x.get()), f(y.get()))
    cutensor.contraction(alpha, x, a, y, b, beta, z, c)
    exact = alpha * ref(lambda v: v) + (beta * old if beta else 0)
    k = np.prod([sizes[i] for i in set(a + b) - set(c)])
    eps = np.finfo(np.dtype(dtype)).eps
    bound = (4 * k + 8) * eps * (abs(alpha) * ref(np.abs) + abs(beta) * np.abs(old))
    assert (np.abs(z.get() - exact) <= bound).all(), (pattern, sizes, alpha, beta, dtype)


S = dict(L=60, i=70, j=70, k=40, n=1, u=300, v=20, P=30, a=50, g=500)
ours = [
    ("nikL,njkL->nij", {}), ("Lij,jk->ikL", {}), ("uvP,ui->ivP", {}), ("ig,jg->ij", {}),
    ("ig,jg->ji", dict(alpha=-2.5)), ("Lij,jk->ikL", dict(alpha=0.3, beta=-1.7)), ("ig,jg->ij", dict(beta=1.0)),
    ("ig,jg->ij", dict(gaps=("ig1", "jg1", "ij1"))), ("gi,gj->ij", {}),
]
others = [
    ("ij,j->i", {}), ("ig,ig->i", {}), ("iaj,jgi->ag", {}), ("ig,jg->ij", dict(dtype="f4")),
    ("ig,jg->ij", dict(dtype="c16")), ("ig,jg->ij", dict(alpha=0.0, beta=2.0)),
]
for pattern, more in ours + others:
    run(pattern, S, **more)
if len(sys.argv) > 1:
    log = [json.loads(line) for line in open(sys.argv[1])]
    tensor = [c for c in log if c.get("type") == "tensor"]
    assert len(tensor) == len(ours) + len(others), len(tensor)
    assert all(c["path"] in ("emulated", "native") for c in tensor[: len(ours)]), tensor[: len(ours)]
    assert all(c["path"] == "cublas" for c in tensor[len(ours):]), tensor[len(ours):]
print(f"PASS {len(ours) + len(others)} contractions")
