"""Day-count conventions, computed in exact rational arithmetic.

Every year fraction is returned as a ``fractions.Fraction``. Day-count
fractions are ratios of integers by definition, so there is no reason to
introduce rounding at this layer; rounding is deferred to the single place
where floats are unavoidable (the discount kernel) and is bounded there by
the certification layer.
"""

from __future__ import annotations

import calendar as _cal
from datetime import date
from enum import Enum
from fractions import Fraction

from .dates import add_months, is_month_end


class DayCount(str, Enum):
    ACT_365F = "ACT/365F"
    ACT_360 = "ACT/360"
    ACT_ACT_ISDA = "ACT/ACT-ISDA"
    ACT_ACT_ICMA = "ACT/ACT-ICMA"
    THIRTY_360 = "30/360"  # Bond Basis (ISDA 2006 4.16(f))
    THIRTY_E_360 = "30E/360"  # Eurobond Basis (ISDA 2006 4.16(g))


_ALIASES = {
    "ACT/365F": DayCount.ACT_365F,
    "ACT/365": DayCount.ACT_365F,
    "ACT/365 FIXED": DayCount.ACT_365F,
    "ACT/360": DayCount.ACT_360,
    "ACT/ACT-ISDA": DayCount.ACT_ACT_ISDA,
    "ACT/ACT ISDA": DayCount.ACT_ACT_ISDA,
    "ACT/ACT": DayCount.ACT_ACT_ICMA,
    "ACT/ACT-ICMA": DayCount.ACT_ACT_ICMA,
    "ACT/ACT ICMA": DayCount.ACT_ACT_ICMA,
    "30/360": DayCount.THIRTY_360,
    "30/360 BOND": DayCount.THIRTY_360,
    "30E/360": DayCount.THIRTY_E_360,
}


def parse_daycount(text: str) -> DayCount:
    try:
        return _ALIASES[text.strip().upper()]
    except KeyError:
        raise ValueError(f"unknown day-count convention {text!r}; known: {sorted(_ALIASES)}") from None


def _days_in_year(y: int) -> int:
    return 366 if _cal.isleap(y) else 365


def _thirty_360(d1: date, d2: date, european: bool) -> Fraction:
    dd1, dd2 = d1.day, d2.day
    if dd1 == 31:
        dd1 = 30
    if european:
        if dd2 == 31:
            dd2 = 30
    elif dd2 == 31 and dd1 == 30:
        dd2 = 30
    days = 360 * (d2.year - d1.year) + 30 * (d2.month - d1.month) + (dd2 - dd1)
    return Fraction(days, 360)


def _act_act_isda(d1: date, d2: date) -> Fraction:
    if d1.year == d2.year:
        return Fraction((d2 - d1).days, _days_in_year(d1.year))
    first = Fraction((date(d1.year + 1, 1, 1) - d1).days, _days_in_year(d1.year))
    last = Fraction((d2 - date(d2.year, 1, 1)).days, _days_in_year(d2.year))
    return first + (d2.year - d1.year - 1) + last


def _act_act_icma(d1: date, d2: date, ref_start: date, ref_end: date, freq: int) -> Fraction:
    """ICMA Rule 251, with notional reference periods for irregular stubs.

    A regular period contributes exactly ``1/freq``. For a long first stub the
    accrual is split at the reference start and the earlier part is measured
    against the notional period preceding it; a long final stub is split
    forward in the same way.
    """
    months = 12 // freq
    ref_days = (ref_end - ref_start).days
    if ref_days <= 0:
        raise ValueError("ICMA reference period must be non-empty")
    if d2 <= ref_end:
        if d1 >= ref_start:
            return Fraction((d2 - d1).days, freq * ref_days)
        # Long first period: walk back through notional periods anchored at
        # ref_start (iteratively -- a recursive walk overflowed the stack on a
        # 995-year zero found by the fuzzer).
        eom = is_month_end(ref_start)
        total = Fraction(0)
        hi = d2
        if d2 > ref_start:
            total += Fraction((d2 - ref_start).days, freq * ref_days)
            hi = ref_start
        k = 0
        while True:
            p_end = add_months(ref_start, -k * months, eom)
            p_start = add_months(ref_start, -(k + 1) * months, eom)
            a, b = max(d1, p_start), min(hi, p_end)
            if b > a:
                total += Fraction((b - a).days, freq * (p_end - p_start).days)
            if d1 >= p_start:
                return total
            k += 1
    if d1 < ref_start:
        raise ValueError("ICMA: accrual period straddles both ends of its reference period")
    total = _act_act_icma(d1, ref_end, ref_start, ref_end, freq)
    eom = is_month_end(ref_end)  # notional periods keep the end-of-month rule (ISDA 1998 example)
    i = 0
    while True:
        new_start = add_months(ref_end, months * i, eom)
        new_end = add_months(ref_end, months * (i + 1), eom)
        if d2 < new_end:
            break
        total += Fraction(1, freq)
        i += 1
    return total + _act_act_icma(new_start, d2, new_start, new_end, freq)


def year_fraction(
    dc: DayCount,
    d1: date,
    d2: date,
    ref_start: date | None = None,
    ref_end: date | None = None,
    freq: int | None = None,
) -> Fraction:
    """Exact year fraction between ``d1`` and ``d2`` (antisymmetric)."""
    if d1 == d2:
        return Fraction(0)
    if d1 > d2:
        return -year_fraction(dc, d2, d1, ref_start, ref_end, freq)
    if dc is DayCount.ACT_365F:
        return Fraction((d2 - d1).days, 365)
    if dc is DayCount.ACT_360:
        return Fraction((d2 - d1).days, 360)
    if dc is DayCount.ACT_ACT_ISDA:
        return _act_act_isda(d1, d2)
    if dc is DayCount.THIRTY_360:
        return _thirty_360(d1, d2, european=False)
    if dc is DayCount.THIRTY_E_360:
        return _thirty_360(d1, d2, european=True)
    if dc is DayCount.ACT_ACT_ICMA:
        if ref_start is None or ref_end is None or not freq:
            raise ValueError("ACT/ACT-ICMA needs a reference period and a coupon frequency")
        return _act_act_icma(d1, d2, ref_start, ref_end, freq)
    raise AssertionError(dc)
