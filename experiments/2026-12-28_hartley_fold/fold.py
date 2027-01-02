"""STRATA's dense tail with folded Hartley matrices, FP32 on the CPU: python3 fold.py [n]

cas(2 pi m j/n) = cos + sin. Modes m and -m share both parts, and so do nodes j and n-j. With sums and
differences of mirrored entries first, one n x M product becomes a cosine and a sine product of about
n/2 x M/2: half the multiply-adds. Folding j about n/4 as well splits each by the parity of m: a quarter.
"""
import os
import sys
import numpy as np
sys.path.insert(0, os.environ.get("STRATA", "/path/to/home/STRATA"))
import strata


class Axis:
    """Forward and backward transform of one axis for modes -c..c, stored as cos and sin parts."""
    def __init__(self, n, c, levels):
        assert n % 4 == 0 and c < n//2
        self.n, self.c, self.levels, self.flop = n, c, levels, 0
        self.m = np.arange(c, -1, -1)                       # highest first, as in STRATA
        angle = 2*np.pi/n*(np.outer(self.m, np.arange(n//2 + 1)) % n)
        self.cos, self.sin = np.cos(angle).astype(np.float32), np.sin(angle).astype(np.float32)

    def product(self, mat, x):
        self.flop += 2*mat.shape[0]*mat.shape[1]*x.shape[1]
        return mat @ x

    def half(self, mat, x, even):
        """mat (modes, 0..n/2) times x. cos(m(n/2-j)) = (-1)^m cos(mj), sin has the other sign."""
        if self.levels < 2:
            return self.product(mat, x)
        h = self.n//4
        out = np.empty((len(mat), x.shape[1]), np.float32)
        a, b = x[:h], x[:h:-1]
        for parity in (0, 1):
            pick = self.m % 2 == parity
            sign = 1 if (parity == 0) == even else -1
            y = np.concatenate([a + b if sign > 0 else a - b, x[h:h + 1]])
            out[pick] = self.product(mat[pick, :h + 1], y)
        return out

    def forward(self, x):
        n, h = self.n, self.n//2
        e, o = x[:h + 1].copy(), x[:h + 1].copy()
        e[1:h] += x[:h:-1]
        o[1:h] -= x[:h:-1]
        o[[0, h]] = 0
        return self.half(self.cos, e, True), self.half(self.sin, o, False)

    def backward(self, even, odd):
        """even and odd are the coefficients of cos and sin."""
        n, h = self.n, self.n//2
        if self.levels < 2:
            c, s = self.product(self.cos.T, even), self.product(self.sin.T, odd)
        else:
            q, parts = n//4, []
            for mat, x, is_cos in ((self.cos, even, True), (self.sin, odd, False)):
                p = [self.product(mat[self.m % 2 == k, :q + 1].T, x[self.m % 2 == k]) for k in (0, 1)]
                full = np.empty((h + 1, x.shape[1]), np.float32)
                full[:q + 1] = p[0] + p[1]
                mirrored = p[0] - p[1] if is_cos else p[1] - p[0]
                full[q + 1:] = mirrored[:q][::-1]
                parts.append(full)
            c, s = parts
        out = np.empty((n, even.shape[1]), np.float32)
        out[:h + 1] = c + s
        out[h + 1:] = (c - s)[1:h][::-1]
        return out


def solve(q, green, axes):
    """Modes per axis are kept as (cos, sin) stacks; the Green function is even in every mode."""
    x = q
    for a in axes:                                          # contract the leading axis, rotate
        shape = x.shape
        c, s = a.forward(x.reshape(shape[0], -1))
        x = np.moveaxis(np.concatenate([c, s]).reshape(-1, *shape[1:]), 0, -1)
    x = x*green
    for a in axes:
        shape = x.shape
        y = x.reshape(shape[0], -1)
        k = a.c + 1
        x = np.moveaxis(a.backward(y[:k], y[k:]).reshape(-1, *shape[1:]), 0, -1)
    return x


def main(n):
    p = strata.plan(box=(n/3,)*3, grid=(n,)*3, backend="numpy")
    c, tail = p.modes[0], p.tail
    gen = np.random.default_rng(1)
    count = (n//3)**3                                       # one +-1 charge per unit volume
    pos = gen.uniform(0, n/3, (count, 3))
    charge = np.where(np.arange(count) < count//2, 1., -1.)
    charge -= charge.mean()
    mesh = np.zeros((n,)*3)                                 # nearest node instead of the spline
    np.add.at(mesh, tuple((np.rint(pos*3).astype(int) % n).T), charge)
    keep = [np.flatnonzero(f <= c) for f in tail.frequencies]
    trans = [t[:, k] for t, k in zip(tail.transforms, keep)]
    green = tail.green[np.ix_(*keep)]
    f = tail.frequencies[0][keep[0]]
    # Truth in FP64 with the same modes.
    def dense(x, dtype):
        x = x.astype(dtype)
        flop = 0
        for t in trans:
            flop += 2*t.size*x.size//len(x)
            x = np.moveaxis((t.T.astype(dtype) @ x.reshape(len(x), -1)).reshape(-1, *x.shape[1:]), 0, -1)
        x = x*green.astype(dtype)
        for t in trans:
            flop += 2*t.size*x.size//len(x)
            x = np.moveaxis((t.astype(dtype) @ x.reshape(len(x), -1)).reshape(-1, *x.shape[1:]), 0, -1)
        return x, flop
    truth, flop = dense(mesh, np.float64)
    rms = lambda v: np.sqrt(np.mean((v - truth)**2)/np.mean(truth**2))
    print(f"n={n} modes={2*c + 1}")
    print(f"direct  {flop/1e9:7.3f} GFLOP          error {rms(dense(mesh, np.float32)[0]):.2e}")
    # The Green function on (m1,m2,m3) >= 0. A cos or sin pair carries weight 2: its coefficients are
    # (X_m + X_-m) and (X_m - X_-m), that is twice the forward cosine and sine sums.
    m = np.arange(c, -1, -1)
    where = [int(np.flatnonzero(f == v)[0]) for v in m]
    g = green[np.ix_(where, where, where)]
    w = np.where(m == 0, 1., 2.)
    g = g*w[:, None, None]*w[:, None]*w
    stacked = np.concatenate([np.arange(c + 1)]*2)
    g = g[np.ix_(stacked, stacked, stacked)].astype(np.float32)
    for levels in (1, 2):
        axes = [Axis(n, c, levels) for _ in range(3)]
        out = solve(mesh.astype(np.float32), g, axes)
        done = sum(a.flop for a in axes)
        print(f"fold {levels}  {done/1e9:7.3f} GFLOP {flop/done:5.2f}x  error {rms(out):.2e}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 192)
