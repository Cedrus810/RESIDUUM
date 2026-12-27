"""Time of every class of J, K and gradient kernels for one density, by the size of the tasks.
probe.py WATERS BASIS TARGET [TARGET...], or probe.py SYSTEM - TARGET... with a name from systems.py, where the
classes also show the numbers of primitives: a target is J:K:GRADIENT:UNROLLED_J:K_PRIMITIVES:GRADIENT_PRIMITIVES, tasks for each SM (blocks for J); 0 is upstream's size.
With n in front, like n16:4:8:16:2:2, upstream's double kernels instead of df64.
"old" is the library without split_tasks.py. The first target is the reference. Each target runs twice, the second is reported."""
import collections
import ctypes
import os
import sys
import time

import cupy
import numpy as np
import pyscf
from gpu4pyscf import dft
from gpu4pyscf.grad import rhf as grad_rhf
from gpu4pyscf.scf import j_engine, jk

DIR = "/path/to/gpu4pyscf_df64/gpu4pyscf/lib/libgvhf_%s.so"
OLD = [ctypes.CDLL(DIR % x) for x in ("rys_df64_kg", "md_df64_128")]
DF64 = [ctypes.CDLL(DIR % x) for x in ("rys_df64_p", "md_df64_p")]
NATIVE = [ctypes.CDLL(DIR % x) for x in ("rys_base_p", "md_base_p")]
SLICE = {"MD_build_j": 6, "RYS_build_k": 8, "RYS_per_atom_jk_ip1": 8}
sync = cupy.cuda.Device().synchronize
times = collections.Counter()
shells = None


class Timed:
    """A library whose kernels are timed by class."""
    def __init__(self, lib):
        self.lib = lib

    def __getattr__(self, name):
        f = getattr(self.lib, name)
        if name not in SLICE or shells is None:
            return f

        def call(*a):
            sync(); t = time.perf_counter(); r = f(*a); sync()
            times[name, label([a[SLICE[name]][i] for i in (0, 2, 4, 6)])] += time.perf_counter() - t
            return r
        return call


def label(first):
    text = "".join(str(shells[i, 1]) for i in first)
    return text if sys.argv[1].isdigit() else text + " " + ",".join(str(shells[i, 2]) for i in first)


def use(libs):
    for name, mod in list(sys.modules.items()):
        if name.startswith("gpu4pyscf") and mod is not None:
            for attr, lib in (("libvhf_rys", libs[0]), ("libgvhf_rys", libs[0]), ("libvhf_md", libs[1])):
                if hasattr(mod, attr):
                    setattr(mod, attr, Timed(lib))


sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../2026-12-25_df64_systems"))
if not sys.argv[1].isdigit():
    from systems import SYSTEMS
    waters, (atoms, basis) = sys.argv[1], SYSTEMS[sys.argv[1]]
else:
    waters, basis = int(sys.argv[1]), sys.argv[2]
    one = np.array([[0.0, 0.0, 0.1173], [0.0, 0.7572, -0.4692], [0.0, -0.7572, -0.4692]])
    side = int(np.ceil(waters ** (1 / 3)))
    atoms = []
    for w in range(waters):  # the same cluster as bench.py
        c, s = np.cos(w), np.sin(w)
        place = 3.0 * np.array([w % side, w // side % side, w // side**2])
        atoms += [(n, x) for n, x in zip("OHH", one @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) + place)]
mol = pyscf.M(atom=atoms, basis=basis, verbose=0)
cache = f"dm_{waters}_{basis}.npy"
use(OLD)
if not os.path.exists(cache):
    np.save(cache, cupy.asnumpy(dft.RKS(mol, xc="b3lyp").run().make_rdm1()))
dm = cupy.asarray(np.load(cache))
opt_j, opt_k = j_engine._VHFOpt(mol).build(), jk._VHFOpt(mol).build()
table, ref = {}, None
for target in sys.argv[3:]:
    NEW = NATIVE if target[0] == "n" else DF64
    use(OLD if target == "old" else NEW)
    if target != "old":
        n = [int(x) for x in target.lstrip("n").split(":")]
        for lib, name, x in ((NEW[1], "md_j_blocks", n[0]), (NEW[0], "rys_k_tasks", n[1]), (NEW[0], "rys_ip1_tasks", n[2]),
                             (NEW[1], "md_j_unrolled_blocks", n[3]), (NEW[0], "rys_k_prims", n[4]),
                             (NEW[0], "rys_ip1_prims", n[5])):
            ctypes.c_int.in_dll(lib, name).value = x
    for _ in range(2):
        times.clear()
        shells = opt_j.sorted_mol._bas; vj = j_engine.get_j(mol, dm, vhfopt=opt_j)
        shells = opt_k.sorted_mol._bas; vk = jk.get_k(mol, dm, hermi=1, vhfopt=opt_k)
        g = grad_rhf._jk_energy_per_atom(opt_k, dm, 1., .2)
        shells = None
    out = [cupy.asnumpy(x) for x in (vj, vk, g)]
    ref = ref or out
    table[target] = dict(times)
    total = [sum(t for (f, _), t in times.items() if f == name) * 1e3 for name in SLICE]
    print(f"{target:14s} J {total[0]:7.1f} ms  K {total[1]:7.1f} ms  gradient {total[2]:7.1f} ms   difference "
          + " ".join("%.1e" % abs(a - b).max() for a, b in zip(out, ref)), flush=True)
for name in SLICE:
    for t in table:  # how the time is spread over the classes
        x = sorted((v * 1e3 for k, v in table[t].items() if k[0] == name), reverse=True)
        print(f"{name} {t}: {len(x)} classes; ms in classes over 10 / 1 / 0.3 ms / rest:", *(
            "%.0f (%d)" % (sum(y), len(y)) for y in ([v for v in x if lo < v <= hi] for lo, hi in ((10, 1e9), (1, 10), (.3, 1), (0, .3)))))
    print(name, "ms:", *table)
    rows = sorted((k for k in table[sys.argv[3]] if k[0] == name), key=lambda k: -min(t[k] for t in table.values()))
    print("   best of each class: %.1f" % (sum(min(t[k] for t in table.values()) for k in rows) * 1e3))
    for k in rows[:22]:
        print("  ", k[1].ljust(16), *("%8.1f" % (table[t][k] * 1e3) for t in table))
print("PROBE DONE")
