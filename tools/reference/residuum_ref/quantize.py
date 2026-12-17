"""行/列二进制定点化（设计稿 §4.1）。X = RN(2^-a * A)，RN 为整数 nearest-even。"""


def rn_scale(sm: int, sh: int) -> int:
    """RN_even(sm * 2**sh)，纯整数 shift + sticky。"""
    if sh >= 0:
        return sm << sh
    s = -sh
    a = -sm if sm < 0 else sm
    q = a >> s
    rem = a & ((1 << s) - 1)
    half = 1 << (s - 1)
    if rem > half or (rem == half and (q & 1)):
        q += 1
    return -q if sm < 0 else q


def quantize_vector(dec, q: int):
    """对一行（或一列）已解码元素 [(sm, e), ...] 定点化到至多 q 位。

    返回 (ints, a, exact)：
      ints[k] = RN(2^-a * x_k)，|ints[k]| <= 2**q
      a       = 该行的二进制指数
      exact   = 该行是否无量化误差
    a = max(emax + 1 - q, lsb_min)：若整行本来就能用不到 q 位精确表示，
    就停在最低有效位，不把整数无谓放大。
    """
    nz = [(sm, e) for sm, e in dec if sm != 0]
    if not nz:
        return [0] * len(dec), 0, True
    emax = max(abs(sm).bit_length() - 1 + e for sm, e in nz)
    lsb_min = min(e + ((sm & -sm).bit_length() - 1) for sm, e in nz)
    a_floor = emax + 1 - q
    a = max(a_floor, lsb_min)
    ints = [rn_scale(sm, e - a) if sm else 0 for sm, e in dec]
    return ints, a, a_floor <= lsb_min
