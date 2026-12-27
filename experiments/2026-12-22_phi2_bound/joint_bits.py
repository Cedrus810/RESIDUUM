# 默认契约所需模数：现行「两个比值各取最大」对「逐对联合最大」。同一个 2 窗 + 1 字节码下界。
# 用法：python joint_bits.py N dist seed；dist = normal / 2 / 4（4 = 每向量先剥离离群元素，t=4）
# binary64 近似，只作设计参考。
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
    if dist == 'normal':
        X = np.abs(r.standard_normal((N, N)))
    else:
        X = np.abs((r.random((N, N)) * 2 - 1) * .5 * np.exp(float(dist) * r.standard_normal((N, N))))
    e = np.floor(np.log2(X.max(1)))
    if dist == '4':  # 整箱剥离，总数不超过 4
        top = np.floor(np.log2(-np.partition(-X, 5, axis=1)[:, :6]))
        top = -np.sort(-top, axis=1)
        e = top[:, 4]  # 第 5 大元素所在的箱留在稠密部分
    X /= np.exp2(e)[:, None]
    return X, np.where(X < 2, X, 0).sum(1)
(A, la), (B, lb) = make(), make()
sat = lambda X, w: np.minimum(127, np.floor(X * 2.**(6 + 7 * w)))
def code(G):
    m, e = np.frexp(G)
    return np.ldexp(np.floor(m * 8) / 8, e)
G = 0
for w in range(2):
    G = np.maximum(G, code(sat(A, w) @ sat(B, w).T * 2.**(-12 - 14 * w)))
    print(f'N={N} {dist} seed={sys.argv[3]} {w + 1} 窗', end=' ')
    if (G <= 0).any():
        print('归零', int((G <= 0).sum())); continue
    ra, rb = (la[:, None] / G).max(), (lb[None, :] / G).max()
    joint = [((la[:, None] + f * lb[None, :]) / G).max() for f in (1, 2)]
    trunc = N + (8 * 4 if dist == '4' else 0)
    row = {'现行': [], '联合': []}
    for s in range(14, 24):
        qa, qb = budget(s)
        tail = trunc * 2.**-(qa + qb) / G.min()
        row['现行'].append((s, np.log2(rb * 2.**-qa + ra * 2.**-qb + tail) + 53))
        row['联合'].append((s, np.log2(joint[qb - qa] * 2.**-qb + tail) + 53))
    for k, v in row.items():
        s = next((s for s, x in v if x <= 0), None)
        print(f'{k}: s={s} 余量 {-dict(v)[s]:.2f} 位（s-1 差 {dict(v).get(s - 1, 9):.2f}）', end='  ')
    print(flush=True)
