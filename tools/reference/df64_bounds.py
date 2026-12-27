"""Offline absolute bounds for df64.cuh. See docs/df64_bounds.md for assumptions."""
from dataclasses import dataclass
from fractions import Fraction as Q

U = Q(1, 2**24)
ETA = Q(1, 2**150)


class UnsupportedRange(ValueError):
    """Use the reference path if the expression exceeds the model's range."""


def _up(x):
    # Round a nonnegative rational upward to keep long recurrences tractable.
    if not x:
        return Q(0)
    k = x.numerator.bit_length() - x.denominator.bit_length() - 64
    step = Q(2)**k
    return -(-x // step) * step


def _err(m):
    if m > 2**127:
        raise UnsupportedRange("FP32 intermediate too large")
    return U*m + ETA if m else Q(0)


def _rounded(m):
    return m + _err(m)


def _two_sum(a, b):
    # Leave room for all five intermediate additions/subtractions in TwoSum.
    if a+b > 2**120:
        raise UnsupportedRange("TwoSum lacks overflow headroom")
    return _rounded(a+b), _err(a+b)


@dataclass(frozen=True)
class Bound:
    """Upper bounds on |hi|, |lo| and |hi + lo - ideal|. Start with input()."""
    hi: Q
    lo: Q
    error: Q

    @classmethod
    def input(cls, magnitude):
        m = Q(magnitude)
        if not 0 <= m < 2**127:
            raise UnsupportedRange("expected 0 <= |x| <= M < 2**127")
        # If exponent < -74 the constructor uses one rounded float only.
        small = _err(min(m, Q(2)**-74))
        if m < Q(2)**-74:
            return cls(_rounded(m), Q(0), small)
        tail = 2*U*m
        return cls(_up(max(m, Q(2)**-74)), _up(_rounded(tail)),
                   _up(max(small, _err(tail))))

    def output_error(self):
        """Include the binary64 rounding of to_double()."""
        return _up(self.error + (self.hi+self.lo)*Q(2)**-53)

    def accepts(self, atol):
        return self.output_error() <= Q(atol)

    def __add__(self, b):
        return _add(self.hi, self.lo, self.error, b)

    def __sub__(self, b):
        return self + b  # Signs are immaterial for absolute bounds.

    def __mul__(self, b):
        return _finish(*_product(self, b))

    def fma(self, b, c):
        return _add(*_product(self, b), c)


def _finish(s, e, error):
    # h = RN(s+e), v = RN(h-s), l = RN(e-v). No |s| >= |e| assumption.
    r = _err(s+e)
    v_err = _err(e+r)
    l_err = _err(r+v_err)
    return Bound(_up(s+e+r), _up(r+v_err+l_err), _up(error+v_err+l_err))


def _add(h, l, error, b):
    s, residual = _two_sum(h, b.hi)
    low = l+b.lo
    correction = residual + _rounded(low)
    return _finish(s, _rounded(correction),
                   error+b.error+_err(low)+_err(correction))


def _product(a, b):
    # Bound the rounded FMA residual even when a.hi*b.hi underflows.
    m = a.hi*b.hi
    residual = _err(m)
    first = _rounded(residual) + a.hi*b.lo
    second = _rounded(first) + a.lo*b.hi
    inherited = ((a.hi+a.lo)*b.error + (b.hi+b.lo)*a.error + a.error*b.error)
    error = inherited + a.lo*b.lo + _err(residual) + _err(first) + _err(second)
    return _rounded(m), _rounded(second), error
