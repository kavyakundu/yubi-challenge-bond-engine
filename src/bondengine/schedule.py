"""Coupon schedule generation.

Dates are generated from a single anchor (maturity for backward generation,
issue for forward) as ``anchor +/- k * step`` rather than by repeatedly
stepping one period at a time. Iterative stepping drifts (31 -> 30 -> 28 ...)
once a short month clamps the day; anchoring makes every date independent.

Accrual dates are unadjusted (the bond-market norm); only payment dates are
rolled by the business-day convention.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from enum import Enum

from .calendars import BDC, NULL, Calendar
from .dates import add_months

VALID_FREQUENCIES = (0, 1, 2, 3, 4, 6, 12)


class Stub(str, Enum):
    SHORT_FIRST = "short_first"
    LONG_FIRST = "long_first"
    SHORT_FINAL = "short_final"  # forward generation
    LONG_FINAL = "long_final"  # forward generation


@dataclass(frozen=True)
class Period:
    start: date  # accrual start (unadjusted)
    end: date  # accrual end (unadjusted)
    pay: date  # payment date (adjusted)
    ref_start: date  # ICMA notional reference period
    ref_end: date
    stub: bool


class ScheduleError(ValueError):
    pass


def generate(
    issue: date,
    maturity: date,
    freq: int,
    *,
    stub: Stub = Stub.SHORT_FIRST,
    first_coupon: date | None = None,
    eom: bool = False,
    calendar: Calendar = NULL,
    bdc: BDC = BDC.UNADJUSTED,
) -> tuple[Period, ...]:
    if maturity <= issue:
        raise ScheduleError(f"maturity {maturity} must be after issue {issue}")
    if freq not in VALID_FREQUENCIES:
        raise ScheduleError(f"frequency {freq} not in {VALID_FREQUENCIES}")

    def mk(s: date, e: date, rs: date, re: date, is_stub: bool) -> Period:
        return Period(s, e, calendar.adjust(e, bdc), rs, re, is_stub)

    if freq == 0:  # zero coupon: one accrual period, reference = 1 year back from maturity
        return (mk(issue, maturity, add_months(maturity, -12, eom), maturity, False),)

    step = 12 // freq

    if stub in (Stub.SHORT_FINAL, Stub.LONG_FINAL):
        if first_coupon is not None:
            raise ScheduleError("first_coupon is only meaningful for backward generation")
        regular = []
        k = 0
        while True:
            d = add_months(issue, k * step, eom)
            if d >= maturity:
                break
            regular.append(d)
            k += 1
        dates = regular + [maturity]
        periods = []
        for i in range(len(dates) - 1):
            s, e = dates[i], dates[i + 1]
            nominal_end = add_months(issue, (i + 1) * step, eom)
            periods.append(mk(s, e, s, nominal_end, e != nominal_end))
        if stub is Stub.LONG_FINAL and len(periods) >= 2 and periods[-1].stub:
            a, b = periods[-2], periods[-1]
            periods[-2:] = [mk(a.start, b.end, a.ref_start, a.ref_end, True)]
        return tuple(periods)

    # Backward generation from maturity.
    regular_desc = [maturity]
    k = 1
    while True:
        d = add_months(maturity, -k * step, eom)
        if d <= issue:
            break
        if first_coupon is not None and d < first_coupon:
            break
        regular_desc.append(d)
        k += 1
    regular = regular_desc[::-1]  # ascending regular coupon dates (> issue)
    if first_coupon is not None and regular[0] != first_coupon:
        raise ScheduleError(f"first_coupon {first_coupon} is not on the maturity-anchored coupon grid")

    nominal_prev = add_months(maturity, -(len(regular)) * step, eom)  # regular date before regular[0]
    periods: list[Period] = []
    first_is_stub = nominal_prev != issue
    periods.append(mk(issue, regular[0], nominal_prev, regular[0], first_is_stub))
    for i in range(1, len(regular)):
        periods.append(mk(regular[i - 1], regular[i], regular[i - 1], regular[i], False))

    if stub is Stub.LONG_FIRST and first_is_stub and len(periods) >= 2 and first_coupon is None:
        a, b = periods[0], periods[1]
        periods[:2] = [mk(a.start, b.end, b.ref_start, b.ref_end, True)]
    return tuple(periods)
