"""CRT 重构（设计稿 §4.5）：CRT-E 加权和，CRT-G Garner 作为独立 oracle。"""


def crt_e(basis, residues):
    """canonical residues r_l in [0,p_l) -> 居中整数 z in [-half, half]。"""
    S = 0
    for r, p, w in zip(residues, basis.moduli, basis.weights):
        if not 0 <= r < p:
            raise ValueError("residue not canonical")
        S += r * w
    if S >= basis.crt_e_bound:
        raise AssertionError("CRT-E sum exceeds proven bound")
    z = S % basis.P
    return z - basis.P if z > basis.half else z


def crt_g(basis, residues):
    """Garner mixed-radix：x = v0 + v1*p0 + v2*p0*p1 + ...，再居中。"""
    m = basis.moduli
    digits = []
    for j in range(basis.s):
        v = residues[j] % m[j]
        for i in range(j):
            v = ((v - digits[i]) * basis.garner_inv[i][j]) % m[j]
        digits.append(v)
    x, radix = 0, 1
    for v, p in zip(digits, m):
        x += v * radix
        radix *= p
    return x - basis.P if x > basis.half else x
