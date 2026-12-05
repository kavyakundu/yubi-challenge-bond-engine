"""Term sheets -> cash-flow programs.

A ``Bond`` is an immutable description of the contract. Its cash flows are
derived exactly (``Fraction``) from the schedule and day count, so two
evaluations of the same term sheet can never disagree.

Term sheets are TOML. ``preset`` fills market-standard defaults which the
sheet may override field by field, so a change of constraint during review
("make it quarterly, ACT/365F, with a long first stub") is a config edit, not
a code change.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from datetime import date
from fractions import Fraction
from functools import cached_property
from pathlib import Path
from typing import Any

from .calendars import BDC, Calendar, get_calendar, parse_bdc
from .daycount import DayCount, parse_daycount, year_fraction
from .schedule import Period, Stub, generate

PRESETS: dict[str, dict[str, Any]] = {
    # Government securities: semi-annual, 30/360, T+1.
    "IN_GSEC": {"frequency": 2, "daycount": "30/360", "calendar": "IN", "bdc": "following",
                "settlement_days": 1, "ex_coupon_days": 0},
    # State development loans follow the G-Sec conventions.
    "IN_SDL": {"frequency": 2, "daycount": "30/360", "calendar": "IN", "bdc": "following",
               "settlement_days": 1, "ex_coupon_days": 0},
    # Listed corporate bonds: actual-day accrual, payment rolled to a business day.
    "IN_CORP": {"frequency": 1, "daycount": "ACT/ACT-ISDA", "calendar": "IN", "bdc": "following",
                "settlement_days": 1, "ex_coupon_days": 15},
    "IN_TBILL": {"frequency": 0, "daycount": "ACT/365F", "calendar": "IN", "bdc": "following",
                 "settlement_days": 1, "ex_coupon_days": 0},
    "US_TREASURY": {"frequency": 2, "daycount": "ACT/ACT-ICMA", "calendar": "WEEKENDS",
                    "bdc": "following", "settlement_days": 1, "ex_coupon_days": 0},
    "EUROBOND": {"frequency": 1, "daycount": "30E/360", "calendar": "WEEKENDS",
                 "bdc": "following", "settlement_days": 2, "ex_coupon_days": 0},
}


def to_fraction(x: Any) -> Fraction:
    """Exact conversion. Strings are parsed as decimals ("7.18" -> 718/100)."""
    if isinstance(x, Fraction):
        return x
    if isinstance(x, bool):
        raise TypeError("boolean is not a number")
    if isinstance(x, int):
        return Fraction(x)
    if isinstance(x, float):
        # A float in a term sheet is almost always a decimal literal; recover it
        # via repr so 7.18 means 718/100, not 7.17999999999999971578...
        return Fraction(repr(x))
    if isinstance(x, str):
        return Fraction(x.strip())
    raise TypeError(f"cannot convert {type(x).__name__} to an exact number")


class TermSheetError(ValueError):
    pass


@dataclass(frozen=True)
class CashFlow:
    accrual_start: date
    accrual_end: date
    pay: date
    ref_start: date
    ref_end: date
    notional: Fraction  # outstanding during the accrual period
    coupon: Fraction
    principal: Fraction

    @property
    def amount(self) -> Fraction:
        return self.coupon + self.principal


@dataclass(frozen=True)
class Bond:
    id: str
    issue: date
    maturity: date
    coupon: Fraction  # annual rate, e.g. Fraction(718, 10000)
    frequency: int
    daycount: DayCount
    face: Fraction = Fraction(100)
    redemption: Fraction = Fraction(1)  # fraction of outstanding repaid at maturity
    calendar: Calendar = field(default_factory=lambda: get_calendar("NULL"))
    bdc: BDC = BDC.UNADJUSTED
    eom: bool = False
    stub: Stub = Stub.SHORT_FIRST
    first_coupon: date | None = None
    settlement_days: int = 0
    ex_coupon_days: int = 0
    amortization: tuple[tuple[date, Fraction], ...] = ()  # (accrual end date, fraction of face)

    def __post_init__(self) -> None:
        if self.coupon < 0:
            raise TermSheetError(f"{self.id}: negative coupon")
        if self.face <= 0:
            raise TermSheetError(f"{self.id}: face must be positive")
        if self.redemption <= 0:
            raise TermSheetError(f"{self.id}: redemption must be positive")
        if self.frequency == 0 and self.coupon != 0:
            raise TermSheetError(f"{self.id}: zero-frequency bond must have zero coupon")
        if self.ex_coupon_days < 0 or self.settlement_days < 0:
            raise TermSheetError(f"{self.id}: negative day offsets")
        if self.amortization:
            if self.redemption != 1:
                raise TermSheetError(f"{self.id}: amortising bonds must redeem at par")
            total = sum(f for _, f in self.amortization)
            if total > 1:
                raise TermSheetError(f"{self.id}: amortisation exceeds 100% of face")
            if any(f <= 0 for _, f in self.amortization):
                raise TermSheetError(f"{self.id}: amortisation amounts must be positive")

    @cached_property
    def periods(self) -> tuple[Period, ...]:
        return generate(
            self.issue, self.maturity, self.frequency, stub=self.stub,
            first_coupon=self.first_coupon, eom=self.eom, calendar=self.calendar, bdc=self.bdc,
        )

    def accrual(self, d1: date, d2: date, p: Period) -> Fraction:
        return year_fraction(self.daycount, d1, d2, p.ref_start, p.ref_end, self.frequency or 1)

    @cached_property
    def cashflows(self) -> tuple[CashFlow, ...]:
        amort = {d: f * self.face for d, f in self.amortization}
        ends = {p.end for p in self.periods}
        stray = [d for d in amort if d not in ends or d == self.maturity]
        if stray:
            raise TermSheetError(f"{self.id}: amortisation dates {stray} are not interim coupon dates")
        outstanding = self.face
        flows = []
        for p in self.periods:
            coupon = outstanding * self.coupon * self.accrual(p.start, p.end, p)
            if p.end == self.maturity:
                principal = outstanding * self.redemption
            else:
                principal = amort.get(p.end, Fraction(0))
            flows.append(CashFlow(p.start, p.end, p.pay, p.ref_start, p.ref_end, outstanding, coupon, principal))
            outstanding -= amort.get(p.end, Fraction(0))
        return tuple(flows)

    def settlement_date(self, trade_date: date) -> date:
        return self.calendar.advance(trade_date, self.settlement_days)


def bond_from_dict(d: dict[str, Any]) -> Bond:
    d = dict(d)
    preset = d.pop("preset", None)
    if preset is not None:
        if preset not in PRESETS:
            raise TermSheetError(f"unknown preset {preset!r}; known: {sorted(PRESETS)}")
        d = {**PRESETS[preset], **d}
    try:
        bid = str(d.pop("id"))
        issue = d.pop("issue")
        maturity = d.pop("maturity")
        if not isinstance(issue, date) or not isinstance(maturity, date):
            raise TermSheetError(f"{bid}: issue/maturity must be TOML dates")
        kw: dict[str, Any] = dict(
            id=bid,
            issue=issue,
            maturity=maturity,
            coupon=to_fraction(d.pop("coupon", 0)) / 100,  # term sheets quote percent
            frequency=int(d.pop("frequency")),
            daycount=parse_daycount(d.pop("daycount")),
            face=to_fraction(d.pop("face", 100)),
            redemption=to_fraction(d.pop("redemption", 100)) / 100,
            calendar=get_calendar(d.pop("calendar", "NULL")),
            bdc=parse_bdc(d.pop("bdc", "unadjusted")),
            eom=bool(d.pop("eom", False)),
            stub=Stub(d.pop("stub", "short_first")),
            first_coupon=d.pop("first_coupon", None),
            settlement_days=int(d.pop("settlement_days", 0)),
            ex_coupon_days=int(d.pop("ex_coupon_days", 0)),
            amortization=tuple(
                (a["date"], to_fraction(a["percent"]) / 100) for a in d.pop("amortization", [])
            ),
        )
    except KeyError as e:
        raise TermSheetError(f"term sheet missing field {e}") from None
    if d:
        raise TermSheetError(f"{kw['id']}: unknown term-sheet fields {sorted(d)}")
    return Bond(**kw)


def load_bonds(path: str | Path) -> list[Bond]:
    data = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    bonds = [bond_from_dict(b) for b in data.get("bond", [])]
    ids = [b.id for b in bonds]
    if len(ids) != len(set(ids)):
        raise TermSheetError("duplicate bond ids in term-sheet file")
    return bonds
