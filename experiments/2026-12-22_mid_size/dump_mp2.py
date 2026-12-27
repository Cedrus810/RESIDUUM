"""dump_mp2.py OUT: 8 of the 80 matrices (ia|P) of the DF-MP2 example as raw binary64,
8 x nvir x naux. Repo root, same environment as benchmarks/application/df_scf.py."""
import runpy
import sys

import cupy
from gpu4pyscf.mp import dfmp2_addons

path = sys.argv[1]


def save(mol, cderi, *args, **kwargs):
    x = cupy.ascontiguousarray(cderi[::10]).get()
    x.tofile(path)
    print("saved", x.shape, x.dtype, flush=True)
    raise SystemExit(0)


dfmp2_addons.get_dfmp2_energy_pair_intra = save
sys.argv = ["df_scf.py", "16", "mp2", "def2-tzvpp"]
runpy.run_path("benchmarks/application/df_scf.py", run_name="__main__")
