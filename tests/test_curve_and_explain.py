"""Curve bootstrap, adjoint sensitivities, strip/reconstitution, Shapley attribution."""

from datetime import date, timedelta
from fractions import Fraction

import numpy as np
import pytest
from hypothesis import given, strategies as st

from bondengine.compile import compile_bond
from bondengine.curve import BootstrapError, CurveBook, ParInstrument, ZeroCurve, _par_residual, bootstrap
from bondengine.explain import explain_bond, shapley, waterfall
from bondengine.instruments import bond_from_dict

from conftest import make_bond

D = date
TENORS = [0.5, 1, 2, 3, 5, 7, 10, 15, 20, 30]
PAR = [0.062, 0.0635, 0.065, 0.0662, 0.068, 0.069, 0.0705, 0.0712, 0.0718, 0.072]
SETTLE = D(2026, 12, 7)


def book():
    bonds = [make_bond(id=f"B{i}", issue=D(2018 + i % 7, 1 + i % 12, 10), maturity=D(2028 + 2 * i, 6, 15),
                       coupon=f"{6 + 0.25 * i:.2f}", daycount=["30/360", "ACT/365F", "ACT/ACT-ICMA"][i % 3])
             for i in range(12)]
    return bonds, CurveBook.from_compiled([compile_bond(b, SETTLE) for b in bonds])


def test_bootstrap_reprices_every_par_instrument():
    curve = bootstrap(TENORS, PAR)
    for t, q in zip(TENORS, PAR):
        assert abs(_par_residual(curve, ParInstrument(t, 2), q)) < 1e-14


@given(st.lists(st.floats(min_value=-0.01, max_value=0.2), min_size=len(TENORS), max_size=len(TENORS)))
def test_bootstrap_robust_to_arbitrary_curves(par):
    # Either a curve that reprices every quote, or a clean BootstrapError
    # (some quote sets imply negative forward discount factors: arbitrage).
    try:
        curve = bootstrap(TENORS, par)
    except BootstrapError:
        return
    for t, q in zip(TENORS, par):
        assert abs(_par_residual(curve, ParInstrument(t, 2), q)) < 1e-13


def test_arbitrage_quotes_rejected():
    with pytest.raises(BootstrapError):
        bootstrap(TENORS, [0.0] * 9 + [0.125])


def test_node_deltas_match_finite_differences():
    _, cb = book()
    curve = bootstrap(TENORS, PAR)
    adj = cb.node_deltas(curve, 0.004)
    h = 1e-6
    for j in range(len(TENORS)):
        up, dn = curve.rates.copy(), curve.rates.copy()
        up[j] += h
        dn[j] -= h
        fd = (cb.dirty(curve.with_rates(up), 0.004) - cb.dirty(curve.with_rates(dn), 0.004)) / (2 * h)
        assert np.allclose(adj[:, j], fd, rtol=1e-7, atol=1e-7)


def test_quote_deltas_through_bootstrap_match_rebuild():
    _, cb = book()
    curve = bootstrap(TENORS, PAR)
    adj = cb.quote_deltas(curve, PAR)
    h = 1e-6
    for k in range(len(PAR)):
        up, dn = list(PAR), list(PAR)
        up[k] += h
        dn[k] -= h
        fd = (cb.dirty(bootstrap(TENORS, up)) - cb.dirty(bootstrap(TENORS, dn))) / (2 * h)
        assert np.allclose(adj[:, k], fd, rtol=1e-6, atol=1e-6)


def test_parallel_shift_identity():
    # A parallel move of all par quotes ~ sum of quote deltas; node deltas sum to dP/dz parallel.
    _, cb = book()
    curve = bootstrap(TENORS, PAR)
    nd = cb.node_deltas(curve).sum(axis=1)
    h = 1e-6
    fd = (cb.dirty(curve.with_rates(curve.rates + h)) - cb.dirty(curve.with_rates(curve.rates - h))) / (2 * h)
    assert np.allclose(nd, fd, rtol=1e-7)


def test_z_spread_round_trip_and_spread_delta():
    _, cb = book()
    curve = bootstrap(TENORS, PAR)
    s = np.linspace(-0.002, 0.03, len(cb.ids))
    p = cb.dirty(curve, s)
    assert np.allclose(cb.z_spread(curve, p), s, atol=1e-13)
    h = 1e-7
    fd = (cb.dirty(curve, s + h) - cb.dirty(curve, s - h)) / (2 * h)
    assert np.allclose(cb.spread_delta(curve, s), fd, rtol=1e-7)


def test_strip_reconstitution_no_arbitrage():
    """Bond = sum of its strips. Each strip is an independent zero-coupon term sheet."""
    curve = bootstrap(TENORS, PAR)
    b = make_bond(issue=D(2021, 3, 1), maturity=D(2036, 3, 1), coupon="7.26", daycount="ACT/365F",
                  calendar="WEEKENDS", bdc="following")
    c = compile_bond(b, SETTLE)
    bond_pv = CurveBook.from_compiled([c]).dirty(curve)[0]
    strips = []
    for k, (amt, pay) in enumerate(zip(c.amounts, c.pay_dates)):
        z = bond_from_dict({"id": f"S{k}", "issue": SETTLE - timedelta(days=1), "maturity": pay,
                            "frequency": 0, "daycount": "ACT/365F", "face": str(amt)})
        strips.append(compile_bond(z, SETTLE))
    strip_pv = (CurveBook.from_compiled(strips).dirty(curve) * np.array([float(a) for a in c.amounts]) / 100).sum()
    assert strip_pv == pytest.approx(bond_pv, rel=1e-14)


def test_curve_validation():
    with pytest.raises(ValueError):
        ZeroCurve(np.array([1.0, 0.5]), np.array([0.05, 0.05]))
    with pytest.raises(ValueError):
        bootstrap([1, 2], [0.05])


# ------------------------------------------------------------------ Shapley
def test_shapley_axioms_on_a_known_game():
    # v(S) = (sum of members)^2 has a closed-form Shapley value for 3 players.
    vals = {"a": 1.0, "b": 2.0, "c": 4.0}

    def v(s):
        return sum(vals[i] for i in s) ** 2

    phi = shapley(list(vals), v)
    assert sum(phi.values()) == Fraction(v(frozenset(vals)))  # efficiency, exactly
    # closed form: phi_i = x_i * (sum x) for v = (sum x)^2
    for k, x in vals.items():
        assert phi[k] == Fraction(x * 7)


def test_shapley_null_player_and_order_independence():
    def v(s):
        return (3.0 if "x" in s else 0.0) * (2.0 if "y" in s else 1.0)

    phi = shapley(["x", "y", "z"], v)
    assert phi["z"] == 0  # null player, exactly
    w1, w2 = waterfall(["x", "y", "z"], v), waterfall(["y", "x", "z"], v)
    assert w1["x"] != w2["x"]  # waterfall depends on order ...
    assert shapley(["y", "z", "x"], v) == phi  # ... Shapley does not


def test_bond_pnl_attribution_efficiency_and_dummies():
    curve0 = bootstrap(TENORS, PAR)
    shift = np.array([0.001, 0.001, 0.0008, 0.0005, 0.0, -0.0003, -0.0005, -0.0006, -0.0006, -0.0007])
    curve1 = curve0.with_rates(curve0.rates + shift)
    b = make_bond(issue=D(2022, 6, 15), maturity=D(2034, 6, 15), coupon="7.1")
    a = explain_bond(b, SETTLE, SETTLE + timedelta(days=45), curve0, curve1, 0.004, 0.0055)
    assert sum(Fraction(v) for v in a.shapley.values()) == pytest.approx(Fraction(a.total), abs=1e-12)
    assert a.shapley["spread"] < 0 and a.shapley["time"] > 0  # widening loses, carry earns
    # unchanged spread => spread factor is exactly zero
    a2 = explain_bond(b, SETTLE, SETTLE + timedelta(days=45), curve0, curve1, 0.004, 0.004)
    assert a2.shapley["spread"] == 0.0


def test_attribution_includes_coupon_received():
    curve = bootstrap(TENORS, PAR)
    b = make_bond(issue=D(2022, 12, 20), maturity=D(2032, 12, 20), coupon="8")
    a = explain_bond(b, D(2026, 12, 7), D(2027, 1, 7), curve, curve, 0.0, 0.0)
    # Only time moved: all P&L is carry/roll, and it includes the 4.00 coupon paid on Dec 20.
    assert set(k for k, v in a.shapley.items() if v != 0) == {"time"}
    assert 0 < a.total < 4.0 * 0.25  # roughly one month of carry, not a 4-point jump
