"""Energy, gradient, and J and K of one density matrix, for several systems: upstream's kernels against
df64. systems.py [NAME...] [LABEL,LABEL]: the first library is the reference, default base,df64."""
import ctypes
import sys
import time

import cupy
import numpy as np
import pyscf
from gpu4pyscf import dft
from gpu4pyscf.scf import j_engine, jk

DIR = "/path/to/gpu4pyscf_df64/gpu4pyscf/lib/"
LIBS = {"base": ("rys_base", "md_base"), "df64": ("rys_df64_kg", "md_df64_128"),
        "df64_t": ("rys_df64_kgt", "md_df64_t"),  # smaller tasks, ../2026-12-25_balance
        "df64_p": ("rys_df64_p", "md_df64_p"),  # and divided primitives
        "base_p": ("rys_base_p", "md_base_p")}  # upstream's double kernels with the same tasks


def use(label):
    rys, md = (ctypes.CDLL(DIR + "libgvhf_%s.so" % x) for x in LIBS[label])
    for name, mod in list(sys.modules.items()):
        if name.startswith("gpu4pyscf") and mod is not None:
            for attr, lib in (("libvhf_rys", rys), ("libgvhf_rys", rys), ("libvhf_md", md)):
                if hasattr(mod, attr):
                    setattr(mod, attr, lib)


def cluster(molecules, spacing):
    """Molecules on a cubic grid, each turned by its number in radians about z."""
    side = int(np.ceil(len(molecules) ** (1 / 3)))
    atoms = []
    for n, m in enumerate(molecules):
        c, s = np.cos(n), np.sin(n)
        place = spacing * np.array([n % side, n // side % side, n // side**2])
        atoms += [(a, np.array(x) @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) + place) for a, x in m]
    return atoms


def ferrocene():
    atoms = [("Fe", (0, 0, 0))]
    for z in (1.66, -1.66):
        for n in range(5):
            t = 2 * np.pi * n / 5
            atoms += [(a, (r * np.cos(t), r * np.sin(t), z)) for a, r in (("C", 1.2164), ("H", 2.2964))]
    return atoms


water = [("O", (0, 0, 0.1173)), ("H", (0, 0.7572, -0.4692)), ("H", (0, -0.7572, -0.4692))]
h2s = [("S", (0, 0, 0.1030)), ("H", (0, 0.9616, -0.8240)), ("H", (0, -0.9616, -0.8240))]
hcl = [("Cl", (0, 0, 0)), ("H", (0, 0.9, 0.904))]
hbr = [("Br", (0, 0, 0)), ("H", (0.8, 0.8, 0.8522))]
SYSTEMS = {
    "h2o4_qz": (cluster([water] * 4, 3.0), "cc-pvqz"),
    "mixed": (cluster([h2s, hcl, hbr, water] * 2, 4.2), "def2-tzvpp"),
    "ferrocene": (ferrocene(), "def2-tzvpp"),
    "h2o8_aug": (cluster([water] * 8, 3.0), "aug-cc-pvtz"),
}

if __name__ == "__main__":
    sync = cupy.cuda.Device().synchronize
    names = [x for x in sys.argv[1:] if x in SYSTEMS]
    labels = next((x.split(",") for x in sys.argv[1:] if x not in SYSTEMS), ["base", "df64"])
    for label in labels:  # loads the kernels
        use(label)
        dft.RKS(pyscf.M(atom=water, basis="def2-tzvpp", verbose=0), xc="b3lyp").run().nuc_grad_method().kernel()
    for name in names or SYSTEMS:
        atoms, basis = SYSTEMS[name]
        mol = pyscf.M(atom=atoms, basis=basis, verbose=0)
        print(f"== {name}: {mol.natm} atoms, {mol.nao} functions, l up to {mol._bas[:, 1].max()}, "
              f"largest exponent {max(mol.bas_exp(i).max() for i in range(mol.nbas)):.3g}", flush=True)
        ref = None
        for label in labels:
            use(label)
            mf = dft.RKS(mol, xc="b3lyp")
            mf.max_cycle = 100
            sync(); t0 = time.time(); e = float(mf.kernel())
            sync(); t1 = time.time(); g = np.asarray(mf.nuc_grad_method().kernel())
            sync(); t2 = time.time()
            if ref is None:
                dm = cupy.asarray(mf.make_rdm1())
            vj, vk = cupy.asnumpy(j_engine.get_j(mol, dm)), cupy.asnumpy(jk.get_k(mol, dm, hermi=1))
            line = f"  {label:6s} E={e:.10f} converged={mf.converged} cycles={mf.cycles} SCF={t1 - t0:.2f}s grad={t2 - t1:.2f}s"
            if ref is None:
                ref = e, g, vj, vk
                ej, ek = np.einsum("ij,ji", vj, dm.get()) / 2, np.einsum("ij,ji", vk, dm.get()) / 4
                line += f" max|J|={abs(vj).max():.3g} max|K|={abs(vk).max():.3g} EJ={ej:.6g} EK={ek:.6g}"
            else:
                d = [x - y for x, y in zip((e, g, vj, vk), ref)]
                line += (f" dE={abs(d[0]):.1e} dg={abs(d[1]).max():.1e} | same density: max|dJ|={abs(d[2]).max():.1e} max|dK|={abs(d[3]).max():.1e}"
                         f" dEJ={abs(np.einsum('ij,ji', d[2], dm.get()) / 2):.1e} dEK={abs(np.einsum('ij,ji', d[3], dm.get()) / 4):.1e}")
            print(line, flush=True)
    print("ALL SYSTEMS DONE", flush=True)
