# 从哪个窗口开始：窗口 0 的平均数字 d = 64 sqrt(ratio_A ratio_B) / K（ratio = max l1/inf，扫描已有）对所需模数。
# binary64 近似，只作设计参考。用法：python start_window.py N seed
import json, sys, numpy as np
R = 'src/arithmetic/rns/generated/basis_s%02d.json'
P = {s: int(json.load(open(R % s))['P_hex'], 16) for s in range(2, 25)}
N = int(sys.argv[1]); r = np.random.default_rng(int(sys.argv[2]))
def budget(s):
    b = P[s].bit_length() - (2 * N).bit_length(); b -= 2 * N * 2**b >= P[s]
    return b // 2, b - b // 2
def make(phi):
    X = r.standard_normal((N, N))
    if phi: X = (r.random((N, N)) * 2 - 1) * .5 * np.exp(phi * X)
    X = np.abs(X); top = X.max(1); ratio = (X.sum(1) / top).max()
    X /= np.exp2(np.floor(np.log2(top)))[:, None]
    return X.astype('f4'), X.sum(1).astype('f4'), ratio
def need(G):
    z = int((G <= 0).sum())
    if z: return f'归零{z}'
    ra, rb = float((la[:, None] / G).max()), float((lb[None, :] / G).max())
    for s in range(14, 25):
        qa, qb = budget(s)
        x = np.log2(rb * 2.**-qa + ra * 2.**-qb + N * 2.**-(qa + qb) / float(G.min())) + 53
        if x <= 0: return f's={s}({-x:.2f})'
    return 's>24'
def win(z):
    m, e = np.frexp(np.minimum(127, np.floor(A * np.float32(2.**(6 + z)))) @ np.minimum(127, np.floor(B * np.float32(2.**(6 + z)))).T * np.float32(2.**(-12 - 2 * z)))
    return np.ldexp(np.floor(m * 8) / 8, e)
for phi in (0, .5, .75, 1, 1.25, 1.5, 1.75, 2):
    (A, la, qa_), (B, lb, qb_) = make(phi), make(phi)
    w0, w1 = win(0), win(7)
    print(f'N={N} {"normal" if not phi else f"phi={phi:g}":8s} d={64 * np.sqrt(qa_ * qb_) / N:6.2f}  窗0 {need(w0):12s} 窗1 {need(w1):12s} 0+1 {need(np.maximum(w0, w1)):12s} 真实 {need(A @ B.T)}', flush=True)
