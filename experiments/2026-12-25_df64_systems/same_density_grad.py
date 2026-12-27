"""Gradient of one converged density with upstream's kernels and with df64. same_density_grad.py [NAME...]"""
import sys
import time

import numpy as np
import pyscf
from gpu4pyscf import dft
from systems import SYSTEMS, use

for name in sys.argv[1:] or ["ferrocene"]:
    atoms, basis = SYSTEMS[name]
    use("df64")
    mf = dft.RKS(pyscf.M(atom=atoms, basis=basis, verbose=0), xc="b3lyp")
    mf.max_cycle = 100
    t0 = time.time(); e = float(mf.kernel())
    print(f"== {name}: df64 SCF E={e:.10f} converged={mf.converged} cycles={mf.cycles} {time.time() - t0:.1f}s", flush=True)
    grads = {}
    for label in ("df64", "base"):
        use(label)
        t0 = time.time(); grads[label] = np.asarray(mf.nuc_grad_method().kernel())
        print(f"  {label} max|g|={abs(grads[label]).max():.6g} {time.time() - t0:.1f}s", flush=True)
    d = grads["df64"] - grads["base"]
    print(f"  same density: max|dg|={abs(d).max():.1e} on atom {abs(d).max(1).argmax()}", flush=True)
print("DONE", flush=True)
