# 全尺寸 K=M=N：默认契约（bound <= u S）需要的模数个数，按不同的 S 下界。
# 用法：python bound_bits.py N phi seed。S_ij 用 binary64 BLAS 近似，只作设计参考，不是证明。
import json, sys, numpy as np
R = 'src/arithmetic/rns/generated/basis_s%02d.json'
P = {s: int(json.load(open(R % s))['P_hex'], 16) for s in range(2, 25)}
N, phi = int(sys.argv[1]), float(sys.argv[2])
r = np.random.default_rng(int(sys.argv[3]))
def budget(s):  # 与 plan_bits 相同：最大的 b 使 2K 2^b < P
    b = P[s].bit_length() - (2 * N).bit_length()
    b -= 2 * N * 2**b >= P[s]
    return b // 2, b - b // 2
def make():     # 向量 x K，每个向量除以 2^emax，元素落在 [0, 2)
    X = np.abs((r.random((N, N)) * 2 - 1) * .5 * np.exp(phi * r.standard_normal((N, N))))
    return X / np.exp2(np.floor(np.log2(X.max(1))))[:, None]
A, B = make(), make()
la, lb = A.sum(1), B.sum(1)
def report(name, G):
    z = int((G <= 0).sum())
    if z:
        return print(f'  {name:34s} 归零 {z} 对，不可证', flush=True)
    ra, rb = (la[:, None] / G).max(), (lb[None, :] / G).max()
    out = []
    for s in (18, 19, 20, 21, 22):
        qa, qb = budget(s)
        lhs = rb * 2.**-qa + ra * 2.**-qb + N * 2.**-(qa + qb) / G.min()
        out.append(f's={s}: {np.log2(lhs) + 53:+.2f}')
    print(f'  {name:34s} 超出的位数（<=0 可证） ', '  '.join(out), flush=True)
print(f'N={N} phi={phi:g} seed={sys.argv[3]}', flush=True)
S = A @ B.T
report('真实 S', S)
sat = lambda X, w: np.minimum(127, np.floor(X * 2.**(6 + 7 * w)))
def code(G):    # 2 位尾数，向下取
    m, e = np.frexp(G)
    return np.ldexp(np.floor(m * 8) / 8, e)
W = [sat(A, w) @ sat(B, w).T * 2.**(-12 - 14 * w) for w in range(3)]
report('现行：2 窗取大 + 1 字节码', np.maximum(code(W[0]), code(W[1])))
report('2 窗取大，不压码', np.maximum(W[0], W[1]))
report('现行：3 窗取大 + 1 字节码', np.maximum(np.maximum(code(W[0]), code(W[1])), code(W[2])))
def low(X):     # 去掉首窗后剩下的 7 位
    return np.floor((X * 64 - np.floor(X * 64)) * 128)
L = low(A) @ low(B).T * 2.**-26
report('2 窗相加（不相交数字）', W[0] + L)
a0, b0 = np.floor(A * 64), np.floor(B * 64)
report('2 窗相加 + 交叉项（4 面）', W[0] + L + (a0 @ low(B).T + low(A) @ b0.T) * 2.**-19)
# 首窗非零的元素在次窗里置零：两窗支撑不相交，可以相加
s1 = lambda X: np.where(X * 64 >= 1, 0, sat(X, 1))
report('2 窗相加（支撑不相交）', W[0] + s1(A) @ s1(B).T * 2.**-26)
