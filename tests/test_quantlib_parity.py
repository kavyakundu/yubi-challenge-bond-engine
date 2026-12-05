"""Parity against QuantLib, an independent implementation we did not write.

Covers clean price, accrued interest, implied yield and modified duration for
regular and stub schedules, every supported day count, frequencies 1..12,
end-of-month bonds, and ex-coupon windows.
"""

from datetime import date, timedelta

import numpy as np
import pytest
import QuantLib as ql
from hypothesis import assume, given, strategies as st

from bondengine.compile import SettlementError, compile_bond
from bondengine.dates import is_month_end
from bondengine.kernel import Book

from conftest import make_bond

FREQ = {1: ql.Annual, 2: ql.Semiannual, 4: ql.Quarterly, 12: ql.Monthly}


def qd(d):
    return ql.Date(d.day, d.month, d.year)


def ql_daycount(name, schedule):
    return {
        "ACT/365F": ql.Actual365Fixed(),
        "ACT/360": ql.Actual360(),
        "ACT/ACT-ISDA": ql.ActualActual(ql.ActualActual.ISDA),
        "ACT/ACT-ICMA": ql.ActualActual(ql.ActualActual.ISMA),  # classic mode: coupon reference dates
        "30/360": ql.Thirty360(ql.Thirty360.BondBasis),
        "30E/360": ql.Thirty360(ql.Thirty360.European),
    }[name]


def ql_bond(issue, maturity, freq, dc, coupon, eom=False, ex_days=0):
    sch = ql.Schedule(qd(issue), qd(maturity), ql.Period(FREQ[freq]), ql.NullCalendar(), ql.Unadjusted,
                      ql.Unadjusted, ql.DateGeneration.Backward, eom)
    qdc = ql_daycount(dc, sch)
    if ex_days:
        b = ql.FixedRateBond(0, 100.0, sch, [coupon], qdc, ql.Unadjusted, 100.0, qd(issue), ql.NullCalendar(),
                             ql.Period(ex_days - 1, ql.Days), ql.NullCalendar(), ql.Unadjusted, False)
    else:
        b = ql.FixedRateBond(0, 100.0, sch, [coupon], qdc)
    return b, qdc


@given(
    issue=st.dates(min_value=date(2000, 1, 1), max_value=date(2030, 12, 31)),
    tenor_days=st.integers(min_value=200, max_value=30 * 365),
    freq=st.sampled_from([1, 2, 4, 12]),
    dc=st.sampled_from(["ACT/365F", "ACT/360", "ACT/ACT-ISDA", "ACT/ACT-ICMA", "30/360", "30E/360"]),
    coupon_bp=st.integers(min_value=0, max_value=1500),
    settle_frac=st.floats(min_value=0.0, max_value=0.98),
    y=st.floats(min_value=-0.01, max_value=0.25),
    eom=st.booleans(),
)
def test_price_accrued_yield_duration_parity(issue, tenor_days, freq, dc, coupon_bp, settle_frac, y, eom):
    maturity = issue + timedelta(days=tenor_days)
    eom = eom and is_month_end(maturity)
    settle = issue + timedelta(days=int(settle_frac * tenor_days))
    assume(settle < maturity)
    coupon = coupon_bp / 1e4
    ours = make_bond(issue=issue, maturity=maturity, frequency=freq, daycount=dc,
                     coupon=str(coupon_bp / 100), eom=eom)
    if dc == "ACT/ACT-ICMA" and ours.periods[0].stub:
        # Deliberate divergence: we anchor the stub's notional period on the
        # maturity grid; QuantLib uses (coupon end - tenor), which inherits a
        # Feb clamp (Aug 29 grid vs Aug 28). Pinned in test_regressions.py.
        from bondengine.dates import add_months
        p0 = ours.periods[0]
        assume(p0.ref_start == add_months(p0.end, -12 // freq))
    try:
        c = compile_bond(ours, settle)
    except SettlementError as e:
        assert "yield undefined" in str(e)  # 30/360, zero time to the only remaining flow
        return
    bk = Book.from_compiled([c])
    r = bk.risk_one(0, y)

    qb, qdc = ql_bond(issue, maturity, freq, dc, coupon, eom)
    ql.Settings.instance().evaluationDate = qd(settle)
    rate = ql.InterestRate(y, qdc, ql.Compounded, FREQ[freq])
    q_clean = ql.BondFunctions.cleanPrice(qb, rate, qd(settle))
    q_acc = ql.BondFunctions.accruedAmount(qb, qd(settle))
    q_dur = ql.BondFunctions.duration(qb, rate, ql.Duration.Modified, qd(settle))

    assert r["clean"] == pytest.approx(q_clean, abs=1e-9)
    assert float(c.accrued) == pytest.approx(q_acc, abs=1e-11)
    assert r["modified_duration"] == pytest.approx(q_dur, rel=1e-9, abs=1e-9)

    q_y = ql.BondFunctions.bondYield(qb, ql.BondPrice(q_clean, ql.BondPrice.Clean), qdc, ql.Compounded,
                                     FREQ[freq], qd(settle), 1e-14, 200)
    y_ours = bk.solve_yield_from_clean(np.array([q_clean]))[0]
    assert y_ours == pytest.approx(q_y, abs=1e-9)


@given(
    days_before_coupon=st.integers(min_value=0, max_value=40),
    ex_days=st.integers(min_value=1, max_value=30),
    dc=st.sampled_from(["ACT/365F", "30/360", "ACT/ACT-ICMA"]),
)
def test_ex_coupon_parity(days_before_coupon, ex_days, dc):
    issue, maturity = date(2021, 6, 30), date(2031, 6, 30)
    settle = date(2026, 12, 30) - timedelta(days=days_before_coupon)
    ours = make_bond(issue=issue, maturity=maturity, frequency=2, daycount=dc, coupon="7.5", ex_coupon_days=ex_days)
    c = compile_bond(ours, settle)
    qb, qdc = ql_bond(issue, maturity, 2, dc, 0.075, ex_days=ex_days)
    ql.Settings.instance().evaluationDate = qd(settle)
    rate = ql.InterestRate(0.07, qdc, ql.Compounded, ql.Semiannual)
    assert float(c.accrued) == pytest.approx(ql.BondFunctions.accruedAmount(qb, qd(settle)), abs=1e-11)
    clean = Book.from_compiled([c]).risk_one(0, 0.07)["clean"]
    assert clean == pytest.approx(ql.BondFunctions.cleanPrice(qb, rate, qd(settle)), abs=1e-9)
    assert c.ex_coupon == (0 < days_before_coupon < ex_days)  # settling ON the coupon date is not ex
