"""Calendar-month arithmetic."""

from __future__ import annotations

import calendar as _cal
from datetime import date


def is_month_end(d: date) -> bool:
    return d.day == _cal.monthrange(d.year, d.month)[1]


def add_months(d: date, n: int, eom: bool = False) -> date:
    """Shift ``d`` by ``n`` calendar months.

    The day is clamped to the target month's length (Jan 31 + 1m = Feb 28/29).
    With ``eom=True`` a month-end input always maps to a month-end output
    (Feb 28 + 6m = Aug 31), the end-of-month rule used by bond schedules.
    """
    y, m0 = divmod(d.month - 1 + n, 12)
    y += d.year
    m = m0 + 1
    last = _cal.monthrange(y, m)[1]
    if eom and is_month_end(d):
        return date(y, m, last)
    return date(y, m, min(d.day, last))
