"""Pinned regressions: every bug found by property tests or the fuzzer lives here forever."""

import json
from datetime import date
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
import QuantLib as ql

from bondengine.compile import SettlementError, compile_bond
from bondengine.fuzz import Genome, evaluate
from bondengine.kernel import Book

from conftest import make_bond

D = date


def test_first_period_uses_E_minus_A_for_30_360():
    """Audit incident 3: 30/360 zero, settle Jan 15 before a Jan 31 coupon (QuantLib: 25.971797...)."""
    b = make_bond(issue=D(2000, 1, 1), maturity=D(2012, 1, 31), frequency=1, daycount="30/360", coupon="0")
    c = compile_bond(b, D(2006, 1, 15))
    assert c.exponents == (6 + Fraction(15, 360),)  # not 6 + 16/360
    assert Book.from_compiled([c]).risk_one(0, 0.25)["dirty"] == pytest.approx(25.971797301931748, abs=1e-12)


def test_zero_remaining_fraction_is_allowed_when_other_flows_remain():
    b = make_bond(issue=D(2020, 7, 31), maturity=D(2030, 1, 31), frequency=2, daycount="30/360", coupon="6")
    c = compile_bond(b, D(2027, 1, 30))
    assert c.exponents[0] == 0 and c.exponents[1] == 1
    bk = Book.from_compiled([c])
    p = bk.risk_one(0, 0.05)["dirty"]
    assert bk.solve_yield_from_dirty(np.array([p]))[0] == pytest.approx(0.05, abs=1e-13)


def test_yield_undefined_when_every_flow_is_at_time_zero():
    b = make_bond(issue=D(2020, 7, 31), maturity=D(2027, 1, 31), frequency=2, daycount="30/360", coupon="6")
    with pytest.raises(SettlementError, match="yield undefined"):
        compile_bond(b, D(2027, 1, 30))


def test_icma_single_irregular_period_uses_notional_annual_period():
    """QuantLib's schedule-based ISMA gives 200/532 here; ICMA Rule 251 gives 200/366."""
    b = make_bond(issue=D(2000, 1, 1), maturity=D(2000, 7, 19), frequency=1, daycount="ACT/ACT-ICMA", coupon="0")
    c = compile_bond(b, D(2000, 1, 1))
    assert c.exponents == (Fraction(200, 366),)


HALL = Path(__file__).parent / "fuzz_regressions.json"


@pytest.mark.skipif(not HALL.exists(), reason="no pinned fuzz cases")
@pytest.mark.parametrize("case", json.loads(HALL.read_text()) if HALL.exists() else [])
def test_fuzzer_hall_of_shame_cases_stay_fixed(case):
    ev = evaluate(Genome(**case["genome"]))
    assert ev.status in ("ok", "rejected"), ev.violations


def test_icma_stub_notional_period_is_anchored_on_the_maturity_grid():
    """Maturity Aug 29: the regular grid is Feb 28 / Aug 29, so the short first stub
    (Sep 1 2000 -> Feb 28 2001) is measured against Aug 29 2000 -> Feb 28 2001 (183 days),
    not QuantLib's Feb 28 - 6m = Aug 28 (184 days)."""
    b = make_bond(issue=D(2000, 9, 1), maturity=D(2003, 8, 29), frequency=2, daycount="ACT/ACT-ICMA", coupon="0")
    p0 = b.periods[0]
    assert (p0.ref_start, p0.ref_end) == (D(2000, 8, 29), D(2001, 2, 28))
    assert b.accrual(p0.start, p0.end, p0) == Fraction(180, 2 * 183)


def test_icma_long_first_walk_is_iterative():
    """Fuzzer (seed 2026): a ~995-year zero with a long first period blew the recursion limit."""
    b = make_bond(issue=D(2038, 9, 6), maturity=D(3033, 6, 10), frequency=0, daycount="ACT/ACT-ICMA",
                  coupon="0", stub="long_first")
    c = compile_bond(b, D(2483, 1, 1))
    assert len(c.exponents) == 1 and c.exponents[0] > 549
