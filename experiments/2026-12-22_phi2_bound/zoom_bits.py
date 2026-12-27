# 默认契约所需模数，按窗口放大倍数 2^z：单窗、两窗。1 字节码（2 位尾数）。binary64 近似，只作设计参考。
# 用法：python zoom_bits.py N dist seed；dist = normal / 2 / 4（4 = 先剥离离群元素，t=4）
import json, sys, numpy as np
R = 'src/arithmetic/rns/generated/basis_s%02d.json'
P = {s: int(json.load(open(R % s))['P_hex'], 16) for s in range(2, 25)}
N, dist = int(sys.argv[1]), sys.argv[2]
r = np.random.default_rng(int(sys.argv[3]))
def budget(s):
    b = P[s].bit_length() - (2 * N).bit_length()
    b -= 2 * N * 2**b >= P[s]
    return b // 2, b - b // 2
def make():
    X = r.standard_normal((N, N))
    if dist != 'normal':
        X = (r.random((N, N)) * 2 - 1) * .5 * np.exp(float(dist) * X)
    X = np.abs(X)
    e = np.floor(np.log2(X.max(1)))
    if dist == '4':
        e = np.floor(np.log2(-np.partition(-X, 4, axis=1)[:, 4]))
    X /= np.exp2(e)[:, None]
    return X.astype('f4'), np.where(X < 2, X, 0).sum(1).astype('f4')
(A, la), (B, lb) = make(), make()
trunc = N + (32 if dist == '4' else 0)
def need(G):
    z = int((G <= 0).sum())
    if z:
        return f'归零 {z}'
    ra, rb, g = float((la[:, None] / G).max()), float((lb[None, :] / G).max()), float(G.min())
    for s in range(14, 25):
        qa, qb = budget(s)
        x = np.log2(rb * 2.**-qa + ra * 2.**-qb + trunc * 2.**-(qa + qb) / g) + 53
        if x <= 0:
            return f's={s}({-x:.2f})'
    return 's>24'
def code(G):
    m, e = np.frexp(G)
    return np.ldexp(np.floor(m * 8) / 8, e)
zs = list(range(0, 13, 2)) if dist == 'normal' else list(range(0, 17, 2))
W = {z: code(np.minimum(127, np.floor(A * np.float32(2.**(6 + z)))) @
             np.minimum(127, np.floor(B * np.float32(2.**(6 + z)))).T * np.float32(2.**(-12 - 2 * z))) for z in zs}
print(f'N={N} {dist} seed={sys.argv[3]} 真实 S:', need(A @ B.T))
print('  单窗  ', '  '.join(f'z={z}: {need(W[z])}' for z in zs))
print('  两窗  ', '  '.join(f'{a},{a + d}: {need(np.maximum(W[a], W[a + d]))}' for a in zs for d in (4, 6) if a + d in zs), flush=True)
