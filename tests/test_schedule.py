"""Calendars and schedule generation: structural invariants + edge cases."""

from datetime import date, timedelta

import pytest
from hypothesis import given, strategies as st

from bondengine.calendars import BDC, IN, NULL, WEEKENDS, Calendar, get_calendar, load_calendar
from bondengine.dates import add_months
from bondengine.schedule import ScheduleError, Stub, generate

D = date


def test_add_months_clamps_and_eom():
    assert add_months(D(2026, 1, 31), 1) == D(2026, 2, 28)
    assert add_months(D(2024, 1, 31), 1) == D(2024, 2, 29)
    assert add_months(D(2026, 2, 28), 6) == D(2026, 8, 28)
    assert add_months(D(2026, 2, 28), 6, eom=True) == D(2026, 8, 31)
    assert add_months(D(2026, 3, 15), -15) == D(2024, 12, 15)


def test_business_day_conventions():
    sat = D(2026, 1, 31)  # Saturday, month end
    assert WEEKENDS.adjust(sat, BDC.FOLLOWING) == D(2026, 2, 2)
    assert WEEKENDS.adjust(sat, BDC.MODIFIED_FOLLOWING) == D(2026, 1, 30)
    assert WEEKENDS.adjust(sat, BDC.PRECEDING) == D(2026, 1, 30)
    assert WEEKENDS.adjust(D(2026, 8, 1), BDC.MODIFIED_PRECEDING) == D(2026, 8, 3)
    assert WEEKENDS.adjust(sat, BDC.UNADJUSTED) == sat


def test_indian_fixed_holidays_and_settlement():
    assert not IN.is_business_day(D(2026, 1, 26))  # Republic Day (Monday)
    assert IN.adjust(D(2026, 1, 26), BDC.FOLLOWING) == D(2026, 1, 27)
    # Friday trade, T+1 -> Monday; T+1 over Independence Day (Sat 2026-08-15) is unaffected
    assert IN.advance(D(2026, 12, 4), 1) == D(2026, 12, 7)
    assert IN.advance(D(2026, 10, 1), 1) == D(2026, 10, 5)  # Oct 2 holiday, then weekend


def test_calendar_from_file(tmp_path):
    p = tmp_path / "nse.toml"
    p.write_text('name = "NSE_TEST"\nbase = "IN"\nholidays = [2026-03-04]\n')
    cal = load_calendar(p)
    assert not cal.is_business_day(D(2026, 3, 4))
    assert not cal.is_business_day(D(2026, 1, 26))  # inherited
    assert get_calendar("nse_test") is cal


def _check_structure(periods, issue, maturity):
    assert periods[0].start == issue
    assert periods[-1].end == maturity
    for a, b in zip(periods, periods[1:]):
        assert a.end == b.start  # contiguous, no gaps, no overlaps
    for p in periods:
        assert p.end > p.start
        assert p.ref_end > p.ref_start


issues = st.dates(min_value=D(1995, 1, 1), max_value=D(2060, 1, 1))


@given(issues, st.integers(min_value=1, max_value=60 * 365), st.sampled_from([1, 2, 3, 4, 6, 12]),
       st.sampled_from(list(Stub)), st.booleans())
def test_schedule_structure(issue, days, freq, stub, eom):
    maturity = issue + timedelta(days=days)
    periods = generate(issue, maturity, freq, stub=stub, eom=eom, calendar=WEEKENDS, bdc=BDC.FOLLOWING)
    _check_structure(periods, issue, maturity)
    for p in periods:
        assert WEEKENDS.is_business_day(p.pay) and p.pay >= p.end
    # at most one irregular period
    assert sum(p.stub for p in periods) <= 1


def test_regular_bond_has_no_stub():
    ps = generate(D(2020, 4, 15), D(2030, 4, 15), 2)
    assert len(ps) == 20 and not any(p.stub for p in ps)


def test_short_and_long_first_stub():
    short = generate(D(2020, 3, 10), D(2025, 4, 15), 2)
    assert short[0].stub and short[0].end == D(2020, 4, 15) and short[0].ref_start == D(2019, 10, 15)
    long = generate(D(2020, 3, 10), D(2025, 4, 15), 2, stub=Stub.LONG_FIRST)
    assert long[0].stub and long[0].end == D(2020, 10, 15) and len(long) == len(short) - 1


def test_end_of_month_rule():
    ps = generate(D(2020, 2, 29), D(2030, 8, 31), 2, eom=True)
    assert all(p.end.day in (28, 29, 31) for p in ps)
    assert {p.end.month for p in ps} == {2, 8}
    ends = [p.end for p in ps]
    assert D(2021, 2, 28) in ends and D(2024, 2, 29) in ends and D(2021, 8, 31) in ends


def test_no_day_drift_from_anchor():
    # Iterative stepping would drift 31 -> 30 -> 28; anchoring keeps the 31st where it exists.
    ps = generate(D(2020, 1, 31), D(2025, 7, 31), 4)
    assert [p.end.day for p in ps if p.end.month == 7] == [31] * 6


def test_explicit_first_coupon():
    ps = generate(D(2020, 1, 10), D(2025, 6, 30), 2, first_coupon=D(2020, 12, 30))
    assert ps[0].end == D(2020, 12, 30)
    with pytest.raises(ScheduleError):
        generate(D(2020, 1, 10), D(2025, 6, 30), 2, first_coupon=D(2020, 12, 1))


def test_zero_coupon_single_period():
    ps = generate(D(2026, 9, 1), D(2027, 8, 31), 0)
    assert len(ps) == 1 and ps[0].end == D(2027, 8, 31)


@pytest.mark.parametrize("bad", [dict(freq=5), dict(maturity=D(2020, 1, 1))])
def test_invalid_schedules_rejected(bad):
    kw = dict(issue=D(2020, 1, 1), maturity=D(2030, 1, 1), freq=2) | bad
    with pytest.raises(ScheduleError):
        generate(kw["issue"], kw["maturity"], kw["freq"])
