"""STRATA's dense tail on the folded or the two-stage kernels, for CuPy."""
from pathlib import Path
import cupy as cp
import numpy as np

HEADERS = Path(__file__).resolve().parents[2]/"src/kernels/sm120/fp32"
SPLIT = 32,64,96,128,192                # lengths of the two-stage kernels that were tested


def supported(shape,modes,kind):
    if kind == "lines":
        return all(n in SPLIT and 0 < c < n//2 for n,c in zip(shape,modes))
    if kind == "fold3":
        return all(n%8 == 0 and 1 < c < n//2 for n,c in zip(shape,modes))
    return all(n%4 == 0 and 1 < c < n//2 for n,c in zip(shape,modes))


def choose(shape,modes,non_fft=False):
    """The faster version on an RTX 5090, or None: then keep the dense products."""
    if not non_fft and min(shape) >= 192 and supported(shape,modes,"lines"):
        return "lines"
    if supported(shape,modes,"fold3"):
        return "fold3"
    if not non_fft and min(shape) >= 128 and supported(shape,modes,"lines"):
        return "lines"
    return "hartley" if supported(shape,modes,"hartley") else None


class FastTail:
    """phi = H (G o (H^T q)). plan is a strata.Plan."""
    def __init__(self,plan,kind=None,non_fft=False):
        shape = self.shape = tuple(n>>plan.levels for n in plan.grid)
        modes = self.modes = tuple(plan.modes)
        self.kind = kind or choose(shape,modes,non_fft=non_fft)
        if self.kind is None or not supported(shape,modes,self.kind):
            raise ValueError("mesh not supported")
        space = "hartley_fold3" if self.kind == "fold3" else self.kind
        shape_ns = "hartley" if self.kind == "fold3" else space
        x,y,z = (f"{shape_ns}::Shape<{n},{c}>" for n,c in zip(shape,modes))
        if self.kind == "lines":
            middle = f"lines::middle<{z},{x},{y}>"
            header = '#include "lines.cuh"\n'
        elif self.kind == "fold3":
            middle = f"hartley_fold3::middle<{z},{x},{y}>"
            header = '#include "hartley_fold3.cuh"\n'
        else:
            middle = f"hartley::middle<{z},false,{x},{y}>"
            header = '#include "hartley.cuh"\n'
        names = [f"{space}::{way}<{s}>" for way in ("forward","backward") for s in (x,y)]+[middle]
        module = cp.RawModule(code=header,name_expressions=names,
                              options=("-std=c++17",f"-I{HEADERS}"))
        self.kernels = [module.get_function(name) for name in names]
        # The Green function is even in every mode: keep m >= 0 and count the others in the weights.
        pick = [[int(np.flatnonzero(f == m)[0]) for m in range(c+1)]
                for f,c in zip(plan.tail.frequencies,modes)]
        green = plan.tail.green[np.ix_(*pick)]
        wx,wy,wz = (np.where(np.arange(c+1) > 0,2.,1.) for c in modes)
        green = green*wx[:,None,None]*wy[:,None]
        if self.kind == "lines":        # both signs of mz are present, zeros above the cutoff
            green = np.pad(green/16,((0,0),(0,0),(0,shape[2]//2-modes[2])))
        else:
            green = green*wz
        self.green = cp.asarray(green.transpose(0,2,1),dtype=cp.float32,order="C")

    def __call__(self,charge):
        nx,ny,nz = self.shape
        mx,my,_ = (2*c+1 for c in self.modes)
        fx,fy,bx,by,middle = self.kernels
        a,b = cp.empty((mx,ny,nz),cp.float32),cp.empty((mx,my,nz),cp.float32)
        out = cp.empty(self.shape,cp.float32)
        threads = 192 if self.kind == "fold3" else 128
        step,pairs = (64,mx*(self.modes[1]+1)) if self.kind == "lines" else (32,mx*my)
        def run(kernel,source,target,lines,stride):
            kernel(((lines+step-1)//step,),(threads,),(source,target,np.int32(lines),np.int32(stride)))
        run(fx,cp.ascontiguousarray(charge),a,ny*nz,ny*nz)
        run(fy,a,b,mx*nz,nz)
        middle(((pairs+31)//32,),(threads,),(b,b,self.green))
        run(by,b,a,mx*nz,nz)
        run(bx,a,out,ny*nz,ny*nz)
        return out
