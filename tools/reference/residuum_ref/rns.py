"""RNS basis、居中 residue、INT32 安全块长、分块模 GEMM（设计稿 §4.2、§4.3）。"""
from math import gcd

import numpy as np

INT32_MAX = 2**31 - 1


def generate_moduli(s: int, max_p: int = 255):
    """从 max_p 向下贪心取 s 个两两互素的奇数（signed INT8 居中 residue 通道）。"""
    out = []
    p = max_p if max_p % 2 else max_p - 1
    while len(out) < s and p >= 3:
        if all(gcd(p, x) == 1 for x in out):
            out.append(p)
        p -= 2
    if len(out) < s:
        raise ValueError(f"cannot find {s} pairwise-coprime odd moduli <= {max_p}")
    return out


def centered(x: int, p: int) -> int:
    """x mod p 的居中代表元，范围 [-(p-1)/2, (p-1)/2]（p 为奇数）。"""
    r = x % p
    return r - p if r > (p - 1) // 2 else r


def safe_k(p: int) -> int:
    """从零开始的 INT32 accumulator 能安全累加的项数（§4.3）。"""
    r = (p - 1) // 2
    return INT32_MAX // (r * r)


class Basis:
    def __init__(self, moduli):
        moduli = list(moduli)
        for i, p in enumerate(moduli):
            if p < 3 or p % 2 == 0 or p > 255:
                raise ValueError(f"modulus {p} outside odd [3,255]")
            for q in moduli[:i]:
                if gcd(p, q) != 1:
                    raise ValueError(f"moduli {p},{q} not coprime")
        self.moduli = moduli
        self.s = len(moduli)
        P = 1
        for p in moduli:
            P *= p
        self.P = P
        self.half = (P - 1) // 2          # 居中范围 [-half, half]
        # CRT-E 权重 w_l = (P/p_l) * ((P/p_l)^-1 mod p_l) mod P
        self.weights = []
        for p in moduli:
            Mi = P // p
            self.weights.append((Mi * pow(Mi, -1, p)) % P)
        # 非负权重直接求和的上界与 uint32 limb 数（§4.5）
        self.crt_e_bound = P * sum(p - 1 for p in moduli)
        self.crt_e_limbs = -(-self.crt_e_bound.bit_length() // 32)
        # Garner 常数 inv[i][j] = p_i^-1 mod p_j (i < j)
        self.garner_inv = [[pow(moduli[i], -1, moduli[j]) if i < j else 0
                            for j in range(self.s)] for i in range(self.s)]
        self.safe_k = [safe_k(p) for p in moduli]

    def encode(self, ints):
        """整数矩阵（list of list / object ndarray）-> s 个 int8 居中 residue 平面。"""
        X = np.array(ints, dtype=object)
        planes = []
        for p in self.moduli:
            r = (X % p).astype(np.int64)
            r = np.where(r > (p - 1) // 2, r - p, r)
            planes.append(r.astype(np.int8))
        return planes


def modular_gemm(xr, yr, p: int, chunk: int):
    """单模 GEMM 的 GPU 语义参考：INT32 accumulator 每 chunk 归零、精确约减后并入 residue。

    xr: M×K int8，yr: K×N int8。返回 canonical residue（[0,p)），int64 M×N。
    accumulator 越过 INT32 即 OverflowError（不饱和、不掩盖）。
    """
    K = xr.shape[1]
    x = xr.astype(np.int64)
    y = yr.astype(np.int64)
    res = np.zeros((x.shape[0], y.shape[1]), dtype=np.int64)
    for kc in range(0, K, chunk):
        acc = x[:, kc:kc + chunk] @ y[kc:kc + chunk, :]
        if acc.size and int(np.abs(acc).max()) > INT32_MAX:
            raise OverflowError(f"INT32 accumulator overflow, p={p}, chunk={chunk}")
        res = (res + acc) % p
    return res
