"""Where does DFT spend the GPU? dft.py [df|direct] [waters] [basis]: B3LYP energy and gradient of a
water cluster (geometry of benchmarks/application/df_scf.py), twice; times of the second pass."""
import sys
import time

import cupy
import numpy as np
import pyscf
from gpu4pyscf import dft

kind, waters, basis = sys.argv[1], int(sys.argv[2]), sys.argv[3]
one = np.array([[0.0, 0.0, 0.1173], [0.0, 0.7572, -0.4692], [0.0, -0.7572, -0.4692]])
side = int(np.ceil(waters ** (1 / 3)))
atoms = []
for w in range(waters):
    c, s = np.cos(w), np.sin(w)
    place = 3.0 * np.array([w % side, w // side % side, w // side**2])
    for name, x in zip("OHH", one @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) + place):
        atoms.append((name, x))
mol = pyscf.M(atom=atoms, basis=basis, verbose=0)
sync = cupy.cuda.Device().synchronize
for run in ("first", "second"):
    mf = dft.RKS(mol, xc="b3lyp")
    mf = mf.density_fit() if kind == "df" else mf
    mf.grids.level = 3
    sync(); t0 = time.time_ns(); e = mf.kernel(); sync(); t1 = time.time_ns()
    g = mf.nuc_grad_method().kernel(); sync(); t2 = time.time_ns()
    print(f"{run}: {kind} {waters} H2O {basis} {mol.nao} AOs E {float(e):.10f} |g| {np.abs(np.asarray(g)).max():.8f} cycles {mf.cycles} "
          f"SCF {(t1 - t0) / 1e9:.2f} s gradient {(t2 - t1) / 1e9:.2f} s", flush=True)
