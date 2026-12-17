"""binary64 的位级解码与 RNE 打包（设计稿 §4.1、§4.5）。

全部用 Python 任意精度整数，不经过任何 FP64 算术。
"""
import struct

FRAC_BITS = 52
FRAC_MASK = (1 << FRAC_BITS) - 1
EXP_FIELD_MAX = 0x7FF
SIGN_BIT = 1 << 63
INF_BITS = EXP_FIELD_MAX << FRAC_BITS
MIN_EXP = -1074  # 最小 subnormal 的 lsb 指数


def to_bits(x: float) -> int:
    return struct.unpack("<Q", struct.pack("<d", x))[0]


def from_bits(b: int) -> float:
    return struct.unpack("<d", struct.pack("<Q", b))[0]


def classify(bits: int) -> str:
    """返回 'zero' | 'subnormal' | 'normal' | 'inf' | 'nan'。"""
    exp = (bits >> FRAC_BITS) & EXP_FIELD_MAX
    frac = bits & FRAC_MASK
    if exp == EXP_FIELD_MAX:
        return "inf" if frac == 0 else "nan"
    if exp == 0:
        return "zero" if frac == 0 else "subnormal"
    return "normal"


def decode(bits: int):
    """有限 binary64 -> (sm, e)，精确值 = sm * 2**e，sm 为带符号整数。

    零返回 (0, 0)（零的符号在整数化后不保留）。非有限值抛 ValueError，
    由调用方走 fallback（设计稿 Path C）。
    """
    exp = (bits >> FRAC_BITS) & EXP_FIELD_MAX
    frac = bits & FRAC_MASK
    if exp == EXP_FIELD_MAX:
        raise ValueError("non-finite binary64")
    if exp == 0:
        if frac == 0:
            return 0, 0
        m, e = frac, MIN_EXP
    else:
        m, e = frac | (1 << FRAC_BITS), exp - 1075
    return (-m if bits & SIGN_BIT else m), e


def pack_rne(z: int, e: int) -> int:
    """整数 z、指数 e -> RN_even(z * 2**e) 的 binary64 位模式。

    覆盖 subnormal（渐进下溢）、上溢到 ±inf、进位跨越二进制幂。z == 0 返回 +0。
    """
    if z == 0:
        return 0
    sign = SIGN_BIT if z < 0 else 0
    a = -z if z < 0 else z
    n = a.bit_length()
    top = n - 1 + e                      # floor(log2 |value|)
    t = max(top - FRAC_BITS, MIN_EXP)    # 结果 lsb 的指数
    shift = t - e
    if shift <= 0:
        q = a << (-shift)
    else:
        q = a >> shift
        rem = a & ((1 << shift) - 1)
        half = 1 << (shift - 1)
        if rem > half or (rem == half and (q & 1)):
            q += 1
    # q <= 2**53；把隐含位直接加进指数域，进位到 2**53 时自动升一阶。
    mag = ((t - MIN_EXP) << FRAC_BITS) + q
    if mag >= INF_BITS:
        mag = INF_BITS
    return sign | mag


def pack_rne_ref(z: int, e: int) -> int:
    """独立 oracle：靠 CPython 的正确舍入 int->float 与 int/int 真除法。"""
    if z == 0:
        return 0
    a = abs(z)
    try:
        v = float(a << e) if e >= 0 else a / (1 << (-e))
    except OverflowError:
        v = float("inf")
    return to_bits(-v if z < 0 else v)
