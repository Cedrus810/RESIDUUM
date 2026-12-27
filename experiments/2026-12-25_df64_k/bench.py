"""B3LYP energy and gradient, direct integrals: base, df64_all, df64_k, in one process. bench.py WATERS BASIS [LIBRARIES]"""
import ctypes
import sys
import time

import cupy
import numpy as np
import pyscf
from gpu4pyscf import dft

DIR = "/path/to/gpu4pyscf_df64/gpu4pyscf/lib/"
# label: K and gradient library, J library
LIBS = {"base": ("rys_base", "md_base"), "df64_all": ("rys_df64_all", "md_base"), "df64_k": ("rys_df64_k", "md_base"),
        "df64_k2": ("rys_df64_k2", "md_base"), "df64_jk": ("rys_df64_k2", "md_df64_128"),
        "df64_jkg": ("rys_df64_kg", "md_df64_128"),  # and the gradient kernels
        "df64_t": ("rys_df64_kgt", "md_df64_t"),  # and smaller tasks, ../2026-12-25_balance
        "df64_p": ("rys_df64_p", "md_df64_p"),  # and divided primitives
        "base_p": ("rys_base_p", "md_base_p")}  # upstream's double kernels with the same tasks
waters, basis = int(sys.argv[1]), sys.argv[2]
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
ref = None
for label in sys.argv[3:] or ("base", "base", "df64_jk", "df64_jkg", "df64_jkg", "base"):  # the first is a warm-up
    rys, md = (ctypes.CDLL(DIR + "libgvhf_%s.so" % x) for x in LIBS[label])
    for name, mod in list(sys.modules.items()):
        if name.startswith("gpu4pyscf") and mod is not None:
            for attr, lib in (("libvhf_rys", rys), ("libgvhf_rys", rys), ("libvhf_md", md)):
                if hasattr(mod, attr):
                    setattr(mod, attr, lib)
    mf = dft.RKS(mol, xc="b3lyp")
    mf.grids.level = 3
    sync(); t0 = time.time(); e = float(mf.kernel())
    sync(); t1 = time.time(); g = np.asarray(mf.nuc_grad_method().kernel())
    sync(); t2 = time.time()
    ref = ref or (e, g)
    print(f"{label:8s} E={e:.12f} cycles={mf.cycles} SCF={t1 - t0:.2f}s grad={t2 - t1:.2f}s "
          f"dE={abs(e - ref[0]):.1e} dg={abs(g - ref[1]).max():.1e}", flush=True)
