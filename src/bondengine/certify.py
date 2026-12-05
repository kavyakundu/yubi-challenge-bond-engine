"""Proof path: rigorous enclosures by interval arithmetic.

For a compiled bond (exact rational amounts A_i and exponents E_i) and an
exact input yield, ``price_enclosure`` returns an interval [lo, hi] that is
*guaranteed* to contain the true real-number price: every operation rounds
its lower endpoint down and upper endpoint up (mpmath ``iv``, 128-bit).

From that we derive two certificates:

* **Price certificate**: a proven upper bound on |fast_price - true_price|.
* **Yield certificate**: a proven interval containing the true yield implied
  by an exact price quote. Because P is strictly decreasing in y, it suffices
  to show P(y_lo) > target > P(y_hi) with interval arithmetic.

What this certifies: the arithmetic. What it does not: that the conventions
are the right ones for the instrument -- that is what the QuantLib parity and
hand-computed convention tests are for.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction

from mpmath import iv, mp, mpf

from .compile import Compiled

PREC_BITS = 128


def _iv(q: Fraction):
    return iv.mpf(q.numerator) / iv.mpf(q.denominator)


def _ivf(x: float):
    return iv.mpf(x)  # floats are dyadic rationals: exact


def price_enclosure(c: Compiled, y: float | Fraction):
    """Interval enclosure of the exact dirty price at yield ``y``."""
    old = iv.prec
    iv.prec = PREC_BITS
    try:
        yi = _iv(y) if isinstance(y, Fraction) else _ivf(y)
        x = iv.log(1 + yi / c.comp_freq)
        total = iv.mpf(0)
        for a, e in zip(c.amounts, c.exponents):
            total += _iv(a) * iv.exp(-_iv(e) * x)
        return total
    finally:
        iv.prec = old


@dataclass(frozen=True)
class PriceCertificate:
    fast: float
    lo: float  # rounded outward to float
    hi: float
    abs_error_bound: float  # proven bound on |fast - true|
    rel_error_bound: float

    @property
    def holds(self) -> bool:
        return math.isfinite(self.abs_error_bound)


def certify_price(c: Compiled, y: float, fast_dirty: float) -> PriceCertificate:
    enc = price_enclosure(c, y)
    with mp.workprec(PREC_BITS):
        lo, hi = mpf(enc.a), mpf(enc.b)  # exact copies of the endpoints
        f = mpf(fast_dirty)
        err = max(abs(f - lo), abs(hi - f))  # tiny rounding here is absorbed by nextafter below
    # Round the bound *up* to a float so the published number stays a bound.
    err_f = math.nextafter(float(err), math.inf)
    lo_f = math.nextafter(float(lo), -math.inf)
    hi_f = math.nextafter(float(hi), math.inf)
    return PriceCertificate(fast_dirty, lo_f, hi_f, err_f, math.nextafter(err_f / float(lo), math.inf))


@dataclass(frozen=True)
class YieldCertificate:
    y_lo: float
    y_hi: float
    proven: bool

    @property
    def width(self) -> float:
        return self.y_hi - self.y_lo


def certify_yield(c: Compiled, target_dirty: Fraction, y_fast: float, ulps: int = 4) -> YieldCertificate:
    """Prove the exact yield for ``target_dirty`` lies in [y_lo, y_hi]."""
    t = _iv(target_dirty)
    y_lo, y_hi = y_fast, y_fast
    for _ in range(ulps):
        y_lo = math.nextafter(y_lo, -math.inf)
        y_hi = math.nextafter(y_hi, math.inf)
    for _ in range(40):  # widen geometrically until the sign test is decisive
        p_lo = price_enclosure(c, y_lo)
        p_hi = price_enclosure(c, y_hi)
        with mp.workprec(PREC_BITS):
            decisive = mpf(p_lo.a) > mpf(t.b) and mpf(p_hi.b) < mpf(t.a)
        if decisive:
            return YieldCertificate(y_lo, y_hi, True)
        w = max(y_hi - y_lo, 1e-16)
        y_lo -= w
        y_hi += w
    return YieldCertificate(y_lo, y_hi, False)
