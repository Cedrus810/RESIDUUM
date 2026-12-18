"""参考 GEMM：精确 dyadic 参考 C*，以及 Path A（定点化→RNS→CRT→RNE）的 CPU 规格实现。

只覆盖 M1 支持域：alpha=1, beta=0，有限输入（含 subnormal）。
"""
from fractions import Fraction

import numpy as np

from . import binary64 as b64
from .crt import crt_e
from .quantize import quantize_vector
from .rns import modular_gemm


class PlanRejected(Exception):
    """计划无法被证明（P 不足、非有限输入等），调用方应加 basis 或 fallback。"""


def decode_matrix(A):
    """float64 ndarray -> list of rows of (sm, e)。非有限值 -> PlanRejected。"""
    A = np.asarray(A, dtype=np.float64)
    if not np.isfinite(A).all():
        raise PlanRejected("non-finite input")
    bits = A.view(np.uint64)
    return [[b64.decode(int(v)) for v in row] for row in bits]


def exact_gemm_bits(A, B):
    """C* = RN_even(A @ B)：每个元素精确 dyadic 点积后单次 RNE。返回 uint64 位模式矩阵。"""
    dA, dB = decode_matrix(A), decode_matrix(B)
    M, K, N = len(dA), len(dB), len(dB[0])
    out = np.zeros((M, N), dtype=np.uint64)
    for i in range(M):
        for j in range(N):
            terms = [(dA[i][k][0] * dB[k][j][0], dA[i][k][1] + dB[k][j][1]) for k in range(K)]
            terms = [t for t in terms if t[0]]
            if not terms:
                continue
            e0 = min(e for _, e in terms)
            out[i, j] = b64.pack_rne(sum(m << (e - e0) for m, e in terms), e0)
    return out


def plan_bits(basis, K: int):
    """按 P > 2*K*U*V 给出 A、B 的定点位数 (qA, qB)，U<=2^qA, V<=2^qB。"""
    cap = (basis.P - 1) // (2 * K)
    t = cap.bit_length() - 1          # 2**t <= cap
    qa = t // 2
    qb = t - qa
    if qa < 1:
        raise PlanRejected(f"basis P ({basis.P.bit_length()} bits) too small for K={K}")
    return qa, qb


def emulated_gemm(A, B, basis, qa=None, qb=None, chunk=None):
    """Path A 的完整参考流水线。返回 dict：

    bits  输出 binary64 位模式（uint64 M×N）
    X, Y  定点整数（object ndarray），a, b 行/列指数
    Z     由 RNS + CRT-E 恢复的整数（object ndarray）
    exact_a, exact_b  各行/列是否无量化误差
    """
    dA, dB = decode_matrix(A), decode_matrix(B)
    M, K, N = len(dA), len(dB), len(dB[0])
    if qa is None or qb is None:
        qa, qb = plan_bits(basis, K)

    rows = [quantize_vector(r, qa) for r in dA]
    cols = [quantize_vector([dB[k][j] for k in range(K)], qb) for j in range(N)]
    X = np.array([r[0] for r in rows], dtype=object).reshape(M, K)
    Y = np.array([c[0] for c in cols], dtype=object).reshape(N, K).T
    a = [r[1] for r in rows]
    b = [c[1] for c in cols]

    # 唯一重构认证：P > 2 * K * max U_i * max V_j（宽整数，自身不会溢出）
    U = max((abs(v) for v in X.flat), default=0)
    V = max((abs(v) for v in Y.flat), default=0)
    if not basis.P > 2 * K * U * V:
        raise PlanRejected("unique-CRT bound P > 2*K*U*V not satisfied")

    xr, yr = basis.encode(X), basis.encode(Y)
    res = [modular_gemm(xr[l], yr[l], p, chunk or basis.safe_k[l])
           for l, p in enumerate(basis.moduli)]

    Z = np.empty((M, N), dtype=object)
    bits = np.zeros((M, N), dtype=np.uint64)
    for i in range(M):
        for j in range(N):
            z = crt_e(basis, [int(r[i, j]) for r in res])
            Z[i, j] = z
            bits[i, j] = b64.pack_rne(z, a[i] + b[j])
    return dict(bits=bits, X=X, Y=Y, Z=Z, a=a, b=b, qa=qa, qb=qb,
                exact_a=[r[2] for r in rows], exact_b=[c[2] for c in cols])


def _frac(sm, e):
    return Fraction(sm) * (Fraction(2) ** e)


def quantization_bound(A, B, r):
    """§4.4 的逐元素量化误差界（Fraction，M×N list）：
    |E_A||B| + |A||E_B| + |E_A||E_B|，其中 |E_A_ik| <= 2^(a_i-1)（该行精确则为 0）。
    """
    dA, dB = decode_matrix(A), decode_matrix(B)
    M, K, N = len(dA), len(dB), len(dB[0])
    ea = [Fraction(0) if r["exact_a"][i] else Fraction(2) ** (r["a"][i] - 1) for i in range(M)]
    eb = [Fraction(0) if r["exact_b"][j] else Fraction(2) ** (r["b"][j] - 1) for j in range(N)]
    rowsum = [sum(abs(_frac(*dA[i][k])) for k in range(K)) for i in range(M)]
    colsum = [sum(abs(_frac(*dB[k][j])) for k in range(K)) for j in range(N)]
    return [[ea[i] * colsum[j] + eb[j] * rowsum[i] + K * ea[i] * eb[j]
             for j in range(N)] for i in range(M)]


def exact_product(A, B):
    """AB 的精确有理值（Fraction，M×N list），供误差界测试。"""
    dA, dB = decode_matrix(A), decode_matrix(B)
    M, K, N = len(dA), len(dB), len(dB[0])
    return [[sum(_frac(*dA[i][k]) * _frac(*dB[k][j]) for k in range(K))
             for j in range(N)] for i in range(M)]


def ulp_distance(bits_a, bits_b):
    """两个有限 binary64 位模式矩阵之间的 ULP 距离（无溢出 uint64 有序映射，+0 与 -0 距离为 0）。"""
    sign = np.uint64(1 << 63)
    mask = np.uint64((1 << 63) - 1)
    def key(b):
        b = np.asarray(b, dtype=np.uint64)
        return np.where((b & sign) != 0, sign - (b & mask), sign + b)
    ka, kb = key(bits_a), key(bits_b)
    return np.where(ka >= kb, ka - kb, kb - ka)
