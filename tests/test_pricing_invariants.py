"""Financial invariants of the compiled bond, checked exactly where possible."""

from datetime import date, timedelta
from fractions import Fraction

import numpy as np
import pytest
from hypothesis import assume, given, strategies as st

from bondengine.compile import Measure, SettlementError, compile_bond
from bondengine.instruments import TermSheetError, bond_from_dict, load_bonds
from bondengine.kernel import Book

from conftest import make_bond

D = date

bond_params = st.fixed_dictionaries({
    "issue": st.dates(min_value=D(2005, 1, 1), max_value=D(2026, 1, 1)),
    "tenor_days": st.integers(min_value=100, max_value=40 * 365),
    "frequency": st.sampled_from([1, 2, 4, 12]),
    "daycount": st.sampled_from(["ACT/365F", "ACT/360", "ACT/ACT-ISDA", "ACT/ACT-ICMA", "30/360", "30E/360"]),
    "coupon_bp": st.integers(min_value=0, max_value=2500),
    "stub": st.sampled_from(["short_first", "long_first", "short_final", "long_final"]),
    "settle_frac": st.floats(min_value=0, max_value=0.999),
})


def build(p):
    mat = p["issue"] + timedelta(days=p["tenor_days"])
    b = make_bond(issue=p["issue"], maturity=mat, frequency=p["frequency"], daycount=p["daycount"],
                  coupon=str(Fraction(p["coupon_bp"], 100)), stub=p["stub"])
    settle = p["issue"] + timedelta(days=int(p["settle_frac"] * p["tenor_days"]))
    assume(settle < mat)
    try:
        compile_bond(b, settle)
    except SettlementError as e:  # e.g. 30/360 zero time to the last flow: yield undefined
        assert "yield undefined" in str(e)
        assume(False)
    return b, settle


@given(bond_params, st.floats(min_value=-0.02, max_value=0.4))
def test_price_strictly_decreasing_and_convex_in_yield(p, y):
    b, settle = build(p)
    bk = Book.from_compiled([compile_bond(b, settle)])
    pr = [bk.risk_one(0, v)["dirty"] for v in (y - 1e-3, y, y + 1e-3)]
    assert pr[0] > pr[1] > pr[2]
    assert pr[0] + pr[2] > 2 * pr[1]  # convexity
    r = bk.risk_one(0, y)
    assert r["modified_duration"] > 0 and r["convexity"] > 0


@given(bond_params, st.floats(min_value=-0.02, max_value=0.4))
def test_yield_price_round_trip(p, y):
    b, settle = build(p)
    bk = Book.from_compiled([compile_bond(b, settle)])
    clean = bk.clean_price(np.array([y]))
    assert bk.solve_yield_from_clean(clean)[0] == pytest.approx(y, abs=1e-12)


@given(bond_params)
def test_cash_flow_conservation(p):
    b, _ = build(p)
    flows = b.cashflows
    assert sum(cf.principal for cf in flows) == b.face * b.redemption  # exact
    assert all(cf.coupon >= 0 for cf in flows)
    # coupon accrual over the life equals coupon x total accrual fraction (exact)
    total = sum(b.accrual(cf.accrual_start, cf.accrual_end, cf) for cf in flows)
    assert sum(cf.coupon for cf in flows) == b.coupon * b.face * total


@given(bond_params)
def test_accrued_bounds(p):
    b, settle = build(p)
    c = compile_bond(b, settle)
    k = next(i for i, cf in enumerate(b.cashflows) if cf.accrual_end > settle)
    assert 0 <= c.accrued <= b.cashflows[k].coupon  # face 100 in these tests


@pytest.mark.parametrize("dc,day,eom", [("30/360", 15, False), ("ACT/ACT-ICMA", 31, True), ("ACT/ACT-ICMA", 15, False)])
@pytest.mark.parametrize("freq", [1, 2, 4, 12])
def test_par_bond_prices_at_par_on_coupon_date(dc, day, eom, freq):
    # Regular periods contribute exactly 1/f under these conventions, so a bond
    # whose coupon equals its yield is worth exactly 100 on a coupon date.
    # (Not for 30/360 on month-end dates: Feb 28 -> Mar 31 counts 33 days.)
    b = make_bond(issue=D(2016, 3, day), maturity=D(2036, 3, day), frequency=freq, daycount=dc, coupon="8.4", eom=eom)
    c = compile_bond(b, D(2026, 3, day))
    assert c.accrued == 0
    assert all(e.denominator == 1 for e in c.exponents)  # integer periods, exactly
    assert Book.from_compiled([c]).risk_one(0, 0.084)["clean"] == pytest.approx(100, abs=1e-12)


def test_thirty_360_month_end_monthly_is_not_regular():
    b = make_bond(issue=D(2016, 3, 31), maturity=D(2036, 3, 31), frequency=12, daycount="30/360", eom=True)
    feb_mar = next(cf for cf in b.cashflows if cf.accrual_end == D(2026, 3, 31))
    assert b.accrual(feb_mar.accrual_start, feb_mar.accrual_end, feb_mar) == Fraction(33, 360)


def test_zero_coupon_closed_form():
    b = bond_from_dict({"id": "Z", "issue": D(2026, 1, 1), "maturity": D(2027, 1, 1), "frequency": 0,
                        "daycount": "ACT/365F"})
    c = compile_bond(b, D(2026, 7, 2))
    p = Book.from_compiled([c]).risk_one(0, 0.065)["dirty"]
    assert p == pytest.approx(100 / 1.065 ** (183 / 365), rel=1e-15)


def test_xirr_measure_uses_actual_payment_dates():
    b = make_bond(issue=D(2020, 1, 15), maturity=D(2030, 1, 15), calendar="WEEKENDS", bdc="following")
    c = compile_bond(b, D(2026, 12, 7), Measure.XIRR)
    assert c.comp_freq == 1
    assert c.exponents[0] == Fraction((c.pay_dates[0] - D(2026, 12, 7)).days, 365)
    assert all(d.weekday() < 5 for d in c.pay_dates)


def test_amortiser_coupons_follow_outstanding():
    b = make_bond(issue=D(2024, 1, 1), maturity=D(2029, 1, 1), frequency=1, daycount="30/360", coupon="10",
                  amortization=[{"date": D(2026, 1, 1), "percent": "25"}, {"date": D(2027, 1, 1), "percent": "25"}])
    f = b.cashflows
    assert [cf.notional for cf in f] == [100, 100, 75, 50, 50]
    assert [cf.coupon for cf in f] == [10, 10, Fraction(15, 2), 5, 5]
    assert [cf.principal for cf in f] == [0, 25, 25, 0, 50]


@pytest.mark.parametrize("sheet,err", [
    ({"coupon": "-1"}, TermSheetError),
    ({"frequency": 0}, TermSheetError),  # zero-frequency bond with non-zero coupon
    ({"amortization": [{"date": D(2025, 1, 15), "percent": "120"}]}, TermSheetError),
    ({"amortization": [{"date": D(2025, 3, 3), "percent": "10"}]}, TermSheetError),
    ({"mystery_field": 1}, TermSheetError),
])
def test_bad_term_sheets_rejected(sheet, err):
    with pytest.raises(err):
        b = make_bond(**sheet)
        b.cashflows


@pytest.mark.parametrize("settle", [D(2019, 12, 31), D(2030, 1, 15), D(2031, 1, 1)])
def test_settlement_outside_life_rejected(settle):
    with pytest.raises(SettlementError):
        compile_bond(make_bond(), settle)


def test_settlement_day_before_maturity_has_one_flow():
    c = compile_bond(make_bond(), D(2030, 1, 14))
    assert len(c.amounts) == 1 and c.amounts[0] == 100 + Fraction(7, 2)


def test_presets_and_overrides(tmp_path):
    p = tmp_path / "b.toml"
    p.write_text('[[bond]]\nid = "G1"\npreset = "IN_GSEC"\nissue = 2024-06-17\nmaturity = 2034-06-17\n'
                 'coupon = "7.10"\n\n[[bond]]\nid = "C1"\npreset = "IN_CORP"\nissue = 2024-03-01\n'
                 'maturity = 2029-03-01\ncoupon = 8.25\nfrequency = 4\n')
    g, c = load_bonds(p)
    assert g.frequency == 2 and g.daycount.value == "30/360" and g.settlement_days == 1
    assert c.frequency == 4 and c.ex_coupon_days == 15
    assert c.coupon == Fraction(825, 10000)  # float literal 8.25 recovered exactly
