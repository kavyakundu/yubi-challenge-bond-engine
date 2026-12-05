"""Business-day calendars and adjustment conventions.

Calendars are data, not code: a calendar is a weekend set plus fixed-date
holiday rules plus explicit dated holidays. Exchange holiday lists change
every year, so production calendars are loaded from TOML files
(``load_calendar``) rather than hard-coded.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from datetime import date, timedelta
from enum import Enum
from pathlib import Path


class BDC(str, Enum):
    UNADJUSTED = "unadjusted"
    FOLLOWING = "following"
    MODIFIED_FOLLOWING = "modified_following"
    PRECEDING = "preceding"
    MODIFIED_PRECEDING = "modified_preceding"


@dataclass(frozen=True)
class Calendar:
    name: str
    weekend: frozenset[int] = frozenset({5, 6})  # Saturday, Sunday
    fixed_holidays: frozenset[tuple[int, int]] = frozenset()  # (month, day) every year
    holidays: frozenset[date] = field(default_factory=frozenset)

    def is_business_day(self, d: date) -> bool:
        if d.weekday() in self.weekend:
            return False
        if (d.month, d.day) in self.fixed_holidays:
            return False
        return d not in self.holidays

    def adjust(self, d: date, bdc: BDC) -> date:
        if bdc is BDC.UNADJUSTED or self.is_business_day(d):
            return d
        if bdc in (BDC.FOLLOWING, BDC.MODIFIED_FOLLOWING):
            out = self._roll(d, +1)
            if bdc is BDC.MODIFIED_FOLLOWING and out.month != d.month:
                out = self._roll(d, -1)
            return out
        out = self._roll(d, -1)
        if bdc is BDC.MODIFIED_PRECEDING and out.month != d.month:
            out = self._roll(d, +1)
        return out

    def advance(self, d: date, business_days: int) -> date:
        """Move ``business_days`` good days forward (T+n settlement)."""
        if business_days < 0:
            raise ValueError("business_days must be non-negative")
        out = d
        for _ in range(business_days):
            out = self._roll(out + timedelta(days=1), +1)
        return out

    def _roll(self, d: date, step: int) -> date:
        for _ in range(366):
            if self.is_business_day(d):
                return d
            d += timedelta(days=step)
        raise ValueError(f"calendar {self.name!r} has no business day within a year of {d}")


NULL = Calendar("NULL", weekend=frozenset())
WEEKENDS = Calendar("WEEKENDS")
# Fixed-date Indian national holidays (Republic Day, Independence Day, Gandhi
# Jayanti). Movable exchange holidays are supplied per year via TOML files.
IN = Calendar("IN", fixed_holidays=frozenset({(1, 26), (8, 15), (10, 2)}))

_REGISTRY: dict[str, Calendar] = {c.name: c for c in (NULL, WEEKENDS, IN)}


def get_calendar(name: str) -> Calendar:
    try:
        return _REGISTRY[name.upper()]
    except KeyError:
        raise ValueError(f"unknown calendar {name!r}; known: {sorted(_REGISTRY)}") from None


def register_calendar(cal: Calendar) -> None:
    _REGISTRY[cal.name.upper()] = cal


def load_calendar(path: str | Path) -> Calendar:
    """Load and register a calendar, e.g.::

        name = "NSE2026"
        base = "IN"                      # optional: inherit rules
        holidays = [2026-03-04, 2026-10-20]
    """
    data = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    base = get_calendar(data["base"]) if "base" in data else WEEKENDS
    cal = Calendar(
        name=data["name"].upper(),
        weekend=base.weekend,
        fixed_holidays=base.fixed_holidays,
        holidays=base.holidays | frozenset(data.get("holidays", [])),
    )
    register_calendar(cal)
    return cal


def parse_bdc(text: str) -> BDC:
    try:
        return BDC(text.strip().lower())
    except ValueError:
        raise ValueError(f"unknown business-day convention {text!r}") from None
