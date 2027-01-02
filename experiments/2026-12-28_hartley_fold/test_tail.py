"""Forces of STRATA with its own tail and with FastTail patched in; no file of STRATA changes."""
import os
import sys
from unittest import mock
import numpy as np
sys.path.insert(0,os.environ.get("STRATA","/path/to/home/STRATA"))
import cupy as cp
import strata
from strata.backends import mesh
from tail import FastTail,choose,supported

rms = lambda v: float(np.sqrt(np.mean(np.asarray(v,dtype=float)**2)))
CASES = [((32,32,32),(96,96,96),8,2.),((28,28,28),(84,84,84),8,2.),((32,64/3,128/3),(96,64,128),8,2.),
         ((64,64,64),(128,128,128),6,1.5),((64,64,64),(192,192,192),8,2.),((64,64,64),(256,256,256),6,1.5)]
bad = 0
for box,grid,order,ratio in CASES[int(sys.argv[1]):int(sys.argv[2])] if len(sys.argv) > 2 else CASES:
    gen = np.random.default_rng(3)
    n = int(np.prod(box))//2*2
    x,q = gen.uniform(0,box,(n,3)),np.where(np.arange(n)%2,1.,-1.)
    options = dict(box=box,grid=grid,assignment_order=order,sigma0=ratio*box[0]/grid[0])
    plan = strata.plan(backend="cuda",**options)
    shape = tuple(m>>plan.levels for m in grid)
    own = plan.compute(x,q)
    charge = gen.normal(size=shape); charge -= charge.mean()
    keep = [np.flatnonzero(f <= m) for f,m in zip(plan.tail.frequencies,plan.modes)]
    from strata.reference.coarse import contract
    t = [m[:,k] for m,k in zip(plan.tail.transforms,keep)]
    truth = contract(contract(charge,[m.T for m in t])*plan.tail.green[np.ix_(*keep)],t)
    single = cp.asarray(charge,cp.float32)
    m = plan.pipeline.mesh
    dense = mesh.hartley(mesh.hartley(single,m.forward)*m.green,m.backward)
    print(f"grid {grid} levels {plan.levels} tail {shape} modes {plan.modes} default {choose(shape,plan.modes)}")
    print(f"  tail alone, against FP64: dense {rms(dense.get()-truth)/rms(truth):.2e}",end="")
    results = {}
    for kind in ("hartley","fold3","lines"):
        if not supported(shape,plan.modes,kind):
            continue
        fast = FastTail(plan,kind)
        error = rms(fast(single).get()-truth)/rms(truth)
        print(f", {kind} {error:.2e}",end="")
        bad += not error < 1e-5
        original,calls = mesh.hartley,[]
        def patched(v,matrices):
            # solve() calls hartley twice around the Green function.
            calls.append(1)
            return fast(v) if len(calls) == 1 else v
        with mock.patch.object(mesh,"hartley",patched), mock.patch.object(m,"green",cp.float32(1)):
            results[kind] = plan.compute(x,q)
        assert len(calls) == 2
    print()
    if n <= 32**3:                        # the FP64 reference takes minutes beyond that
        exact = strata.plan(backend="numpy",**options).compute(x,q).forces
        print(f"  forces against the FP64 reference: own {rms(own.forces-exact)/rms(exact):.2e}"
              +"".join(f", {k} {rms(r.forces-exact)/rms(exact):.2e}" for k,r in results.items()))
    for k,r in results.items():
        d = rms(r.forces-own.forces)/rms(own.forces)
        bad += not d < 1e-5
        print(f"  {k}: forces differ from STRATA's by {d:.2e}, energy by {abs(r.energy/own.energy-1):.1e}")
sys.exit(3 if bad else 0)
