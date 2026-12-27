"""dump_j3c.py OUT_PREFIX: operands of the product j3c.dot(aux_coef) that gpu4pyscf does when it
builds density-fitting integrals (example as in dump_mp2.py). OUT.coef = aux_coef, OUT.j3c =
16384 random rows of j3c; both C-order binary64 with K = 2128 (auxiliary functions)."""
import runpy
import sys

import cupy
import numpy as np
from gpu4pyscf.df import df, int3c2e_bdiv

prefix = sys.argv[1]
decompose, evaluator = df._decompose_j2c, int3c2e_bdiv.Int3c2eOpt.int3c2e_evaluator


def keep_coef(*a, **k):
    coef, tag = decompose(*a, **k)
    x = cupy.ascontiguousarray(coef).get()
    x.tofile(prefix + ".coef")
    print("coef", x.shape, flush=True)
    return coef, tag


def keep_j3c(self, *a, **k):
    out = evaluator(self, *a, **k)

    def evaluate(*b, **c):
        j = out[0](*b, **c)
        pick = np.sort(np.random.default_rng(1).choice(j.shape[0], 16384, replace=False))
        x = cupy.ascontiguousarray(j[cupy.asarray(pick)]).get()
        x.tofile(prefix + ".j3c")
        print("j3c", j.shape, x.shape, flush=True)
        raise SystemExit(0)

    return (evaluate,) + tuple(out[1:])


df._decompose_j2c = keep_coef
int3c2e_bdiv.Int3c2eOpt.int3c2e_evaluator = keep_j3c
sys.argv = ["df_scf.py", "16", "hf", "def2-tzvpp"]
runpy.run_path("benchmarks/application/df_scf.py", run_name="__main__")
