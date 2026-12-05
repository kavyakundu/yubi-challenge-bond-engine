"""Compile (bond, settlement date, yield measure) -> an exponential-sum kernel.

Every yield-based quantity in the engine is a function of the form

    P(x) = sum_i  A_i * exp(-E_i * x)

* street yield (compounded ``f`` times a year):  x = log(1 + y/f),
  E_i = f * (accrual year fraction from settlement to cash flow i)
* effective annual yield / XIRR:                  x = log(1 + y),
  E_i = actual days to payment / 365
* Z-spread over a zero curve:                     x = s, A_i <- A_i * DF(t_i), E_i = t_i

Compilation is the only place where conventions are interpreted. It runs in
exact rational arithmetic, so the fast float kernel and the interval
certifier evaluate *the same exact mathematical object*; any difference
between them is arithmetic error alone, which the certifier bounds.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from enum import Enum
from fractions import Fraction

from .instruments import Bond


class Measure(str, Enum):
    STREET = "street"  # bond-equivalent yield, compounded at coupon frequency
    XIRR = "xirr"  # effective annual yield on actual payment dates (ACT/365F)


class SettlementError(ValueError):
    pass


@dataclass(frozen=True)
class Compiled:
    bond_id: str
    settle: date
    measure: Measure
    comp_freq: int  # compounding frequency f of the yield
    amounts: tuple[Fraction, ...]  # per 100 face, strictly owned by the buyer
    exponents: tuple[Fraction, ...]  # E_i > 0, non-decreasing
    accrual_ends: tuple[date, ...]
    pay_dates: tuple[date, ...]
    accrued: Fraction  # per 100 face (negative inside an ex-coupon window)
    ex_coupon: bool

    @property
    def times(self) -> tuple[Fraction, ...]:
        """ACT/365F time to each payment, used for curve discounting."""
        return tuple(Fraction((p - self.settle).days, 365) for p in self.pay_dates)

    def dirty_from_clean(self, clean: Fraction) -> Fraction:
        return clean + self.accrued


def compile_bond(bond: Bond, settle: date, measure: Measure = Measure.STREET) -> Compiled:
    if settle < bond.issue:
        raise SettlementError(f"{bond.id}: settlement {settle} before issue {bond.issue}")
    if settle >= bond.maturity:
        raise SettlementError(f"{bond.id}: settlement {settle} on/after maturity {bond.maturity}")

    flows = bond.cashflows
    k = next(i for i, cf in enumerate(flows) if cf.accrual_end > settle)
    cur = flows[k]
    per_period = bond.frequency or 1
    # Ex-coupon: the record date is ex_coupon_days before the coupon date; a
    # trade settling *after* the record date does not receive the coupon and
    # carries negative accrued for the days from settlement to the coupon date.
    # (Measured directly, not as accrued_full - coupon: 30/360 is not additive.)
    ex_coupon = bond.ex_coupon_days > 0 and settle > cur.accrual_end - timedelta(days=bond.ex_coupon_days)
    if ex_coupon:
        accrued = -cur.notional * bond.coupon * bond.accrual(settle, cur.accrual_end, cur)
    else:
        accrued = cur.notional * bond.coupon * bond.accrual(cur.accrual_start, settle, cur)

    scale = Fraction(100) / bond.face
    amounts: list[Fraction] = []
    exps: list[Fraction] = []
    ends: list[date] = []
    pays: list[date] = []

    if measure is Measure.STREET:
        f = per_period
        # Remaining fraction of the current period = full period - accrued part
        # (SIFMA "DSC = E - A"). Not yf(settle, end): 30/360 is not additive,
        # and the direct form would make accrued + remaining != one period.
        e = f * (bond.accrual(cur.accrual_start, cur.accrual_end, cur)
                 - bond.accrual(cur.accrual_start, settle, cur))
        for i in range(k, len(flows)):
            cf = flows[i]
            if i > k:
                e += f * bond.accrual(cf.accrual_start, cf.accrual_end, cf)
            amt = cf.amount if not (i == k and ex_coupon) else cf.principal
            if amt:
                amounts.append(amt * scale)
                exps.append(e)
                ends.append(cf.accrual_end)
                pays.append(cf.pay)
    else:
        f = 1
        for i in range(k, len(flows)):
            cf = flows[i]
            amt = cf.amount if not (i == k and ex_coupon) else cf.principal
            days = (cf.pay - settle).days
            if amt and days > 0:
                amounts.append(amt * scale)
                exps.append(Fraction(days, 365))
                ends.append(cf.accrual_end)
                pays.append(cf.pay)

    if not amounts:
        raise SettlementError(f"{bond.id}: no cash flows remain after {settle}")
    if any(x < 0 for x in exps):
        raise SettlementError(f"{bond.id}: negative discount exponent at {settle}")
    if all(x == 0 for x in exps):
        # e.g. 30/360, settling on the 30th for a final coupon on the 31st:
        # the price no longer depends on the yield, so no yield exists.
        raise SettlementError(f"{bond.id}: yield undefined at {settle} (zero time to every cash flow)")
    return Compiled(bond.id, settle, measure, f, tuple(amounts), tuple(exps), tuple(ends), tuple(pays),
                    accrued * scale, ex_coupon)

