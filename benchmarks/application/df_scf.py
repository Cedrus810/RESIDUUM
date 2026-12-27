#!/usr/bin/env python3
"""Real program for the interposer: density-fitted quantum chemistry with gpu4pyscf.

    df_scf.py [molecules] [hf|mp2|<functional>] [basis] [water|ch3i]

Everything runs twice in one process (the first time warms up caches and compiles CuPy
kernels); energies with all digits and both times are printed. Run it with and without
LD_PRELOAD=libresiduum_interpose.so. gpu4pyscf contracts tensors with cuTENSOR if that is
found, which never calls cublasDgemm: CONTRACT_ENGINE=cupy changes that. The first line of
the output says which one is in use. A fair native baseline is the faster of the two.
"""
import gc
import sys
import time

import cupy
import numpy as np
import pyscf
from gpu4pyscf import dft, scf
from gpu4pyscf.lib import cutensor
from gpu4pyscf.mp import dfmp2

waters = int(sys.argv[1]) if len(sys.argv) > 1 else 8
method = sys.argv[2] if len(sys.argv) > 2 else "hf"
basis = sys.argv[3] if len(sys.argv) > 3 else "def2-tzvpp"
# Molecules on a cubic grid, each turned about z by its number.
kind = sys.argv[4] if len(sys.argv) > 4 else "water"
if kind == "water":
    names, spacing = "O H H".split(), 3.0
    one = np.array([[0.0, 0.0, 0.1173], [0.0, 0.7572, -0.4692], [0.0, -0.7572, -0.4692]])
else: # methyl iodide, a heavy element with an effective core potential
    names, spacing = "I C H H H".split(), 5.0
    one = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 2.139]]
                   + [[1.033 * np.cos(t), 1.033 * np.sin(t), 2.468] for t in 2 * np.pi / 3 * np.arange(3)])
side = int(np.ceil(waters ** (1 / 3)))
atoms = []
for w in range(waters):
    c, s = np.cos(w), np.sin(w)
    place = spacing * np.array([w % side, w // side % side, w // side**2])
    for name, x in zip(names, one @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) + place):
        atoms.append((name, x))
mol = pyscf.M(atom=atoms, basis=basis, ecp=basis if kind == "ch3i" else {}, verbose=0)


def timed(f):
    cupy.cuda.Device().synchronize()
    start = time.perf_counter()
    value = f()
    cupy.cuda.Device().synchronize()
    return value, time.perf_counter() - start


print(f"{waters} {'H2O' if kind == 'water' else 'CH3I'}, {method}/{basis}, {mol.nao} AOs, "
      f"contraction by {cutensor.contract_engine or 'cuTENSOR'}")
for run in ("first", "second"):
    mf = (scf.RHF(mol) if method in ("hf", "mp2") else dft.RKS(mol, xc=method)).density_fit()
    mf.conv_tol = 1e-10
    energy, seconds = timed(mf.kernel)
    assert mf.converged
    print(f"{run}: SCF E = {float(energy):.12f} Ha, {mf.cycles} cycles, {seconds:.2f} s")
    if method == "mp2":
        # The integrals of the SCF would leave no room for those of MP2.
        mf.with_df.reset()
        gc.collect()
        cupy.get_default_memory_pool().free_all_blocks()
        mp = dfmp2.DFMP2(mf)
        _, seconds = timed(mp.kernel)
        print(f"{run}: MP2 correlation = {float(mp.e_corr):.12f} Ha, {seconds:.2f} s")
