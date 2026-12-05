"""Day-count conventions: published reference values + QuantLib cross-check."""

from datetime import date, timedelta
from fractions import Fraction

import pytest
import QuantLib as ql
from hypothesis import given, strategies as st

from bondengine.daycount import DayCount, parse_daycount, year_fraction

D = date


# ISDA "EMU and market conventions" (1998) worked examples for ACT/ACT.
@pytest.mark.parametrize(
    "d1,d2,rs,re,freq,isda,icma",
    [
        # regular semi-annual period
        (D(2003, 11, 1), D(2004, 5, 1), D(2003, 11, 1), D(2004, 5, 1), 2,
         Fraction(61, 365) + Fraction(121, 366), Fraction(1, 2)),
        # short first period, annual
        (D(1999, 2, 1), D(1999, 7, 1), D(1998, 7, 1), D(1999, 7, 1), 1,
         Fraction(150, 365), Fraction(150, 365)),
        # long first period, semi-annual
        (D(2002, 8, 15), D(2003, 7, 15), D(2003, 1, 15), D(2003, 7, 15), 2,
         Fraction(334, 365), Fraction(153, 2 * 184) + Fraction(1, 2)),
        # short final period
        (D(1999, 7, 30), D(2000, 1, 30), D(1999, 7, 30), D(2000, 1, 30), 2,
         Fraction(155, 365) + Fraction(29, 366), Fraction(1, 2)),
        # long final period
        (D(1999, 11, 30), D(2000, 4, 30), D(1999, 11, 30), D(2000, 2, 29), 4,
         Fraction(32, 365) + Fraction(120, 366), Fraction(1, 4) + Fraction(61, 4 * 92)),
    ],
)
def test_act_act_reference_values(d1, d2, rs, re, freq, isda, icma):
    assert year_fraction(DayCount.ACT_ACT_ISDA, d1, d2) == isda
    assert year_fraction(DayCount.ACT_ACT_ICMA, d1, d2, rs, re, freq) == icma


@pytest.mark.parametrize(
    "d1,d2,bond,euro",
    [
        (D(2007, 1, 31), D(2007, 2, 28), 28, 28),
        (D(2007, 1, 31), D(2007, 3, 31), 60, 60),
        (D(2007, 2, 28), D(2007, 3, 31), 33, 32),  # the case that separates the two
        (D(2007, 8, 31), D(2008, 2, 29), 179, 179),
        (D(2008, 2, 29), D(2008, 8, 31), 182, 181),
    ],
)
def test_thirty_360_variants(d1, d2, bond, euro):
    assert year_fraction(DayCount.THIRTY_360, d1, d2) == Fraction(bond, 360)
    assert year_fraction(DayCount.THIRTY_E_360, d1, d2) == Fraction(euro, 360)


dates = st.dates(min_value=D(1990, 1, 1), max_value=D(2080, 12, 31))

QL = {
    DayCount.ACT_365F: ql.Actual365Fixed(),
    DayCount.ACT_360: ql.Actual360(),
    DayCount.ACT_ACT_ISDA: ql.ActualActual(ql.ActualActual.ISDA),
    DayCount.THIRTY_360: ql.Thirty360(ql.Thirty360.BondBasis),
    DayCount.THIRTY_E_360: ql.Thirty360(ql.Thirty360.European),
}


def qd(d):
    return ql.Date(d.day, d.month, d.year)


@given(dates, dates, st.sampled_from(list(QL)))
def test_matches_quantlib(d1, d2, dc):
    # Forward intervals only: we define yf(b, a) = -yf(a, b) (antisymmetric);
    # QuantLib applies the 30/360 day rules to reversed dates, which is not.
    d1, d2 = min(d1, d2), max(d1, d2)
    ours = year_fraction(dc, d1, d2)
    theirs = QL[dc].yearFraction(qd(d1), qd(d2))
    # ours is the exact rational rounded once; QuantLib accumulates in floats (1-ulp differences)
    assert float(ours) == pytest.approx(theirs, rel=1e-15, abs=1e-15)


@given(dates, dates, dates, st.sampled_from([DayCount.ACT_365F, DayCount.ACT_360, DayCount.ACT_ACT_ISDA]))
def test_actual_conventions_are_additive_and_antisymmetric(a, b, c, dc):
    assert year_fraction(dc, a, b) + year_fraction(dc, b, c) == year_fraction(dc, a, c)
    assert year_fraction(dc, a, b) == -year_fraction(dc, b, a)


@given(dates, st.sampled_from([1, 2, 4, 12]))
def test_icma_regular_period_is_exactly_one_over_freq(start, freq):
    from bondengine.dates import add_months
    end = add_months(start, 12 // freq)
    assert year_fraction(DayCount.ACT_ACT_ICMA, start, end, start, end, freq) == Fraction(1, freq)


def test_year_fractions_are_exact_rationals():
    yf = year_fraction(DayCount.ACT_365F, D(2026, 1, 1), D(2026, 1, 2))
    assert isinstance(yf, Fraction) and yf == Fraction(1, 365)


def test_icma_requires_reference_period():
    with pytest.raises(ValueError):
        year_fraction(DayCount.ACT_ACT_ICMA, D(2026, 1, 1), D(2026, 6, 1))


def test_parse_aliases():
    assert parse_daycount("act/act") is DayCount.ACT_ACT_ICMA
    assert parse_daycount("30/360") is DayCount.THIRTY_360
    with pytest.raises(ValueError):
        parse_daycount("BUS/252")
