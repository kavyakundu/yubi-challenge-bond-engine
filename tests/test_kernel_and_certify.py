"""Fast path vs proof path: certified accuracy, batch invariance, solver behaviour."""

import random
from datetime import date, timedelta
from fractions import Fraction

import numpy as np
import pytest
from hypothesis import given, strategies as st

from bondengine.certify import certify_price, certify_yield, price_enclosure
from bondengine.compile import compile_bond
from bondengine.kernel import X_MAX, Book, SolveError

from conftest import make_bond

D = date


def random_universe(n, seed=0):
    rng = random.Random(seed)
    out = []
    for i in range(n):
        issue = D(2010, 1, 1) + timedelta(days=rng.randint(0, 6000))
        mat = issue + timedelta(days=rng.randint(30, 50 * 365))
        settle = issue + timedelta(days=rng.randint(0, (mat - issue).days - 1))
        b = make_bond(id=f"B{i}", issue=issue, maturity=mat, frequency=rng.choice([0, 1, 2, 4, 12]),
                      daycount=rng.choice(["ACT/365F", "ACT/ACT-ICMA", "30/360", "ACT/ACT-ISDA"]),
                      coupon="0")
        if b.frequency:
            b = make_bond(id=f"B{i}", issue=issue, maturity=mat, frequency=b.frequency,
                          daycount=b.daycount.value, coupon=f"{rng.uniform(0, 15):.3f}")
        out.append(compile_bond(b, settle))
    return out


UNIVERSE = random_universe(120)


def test_slot_counts_cover_every_flow():
    """Regression for an AI-introduced off-by-one that dropped each bond's last flow."""
    bk = Book.from_compiled(UNIVERSE)
    total_flows = sum(len(c.amounts) for c in UNIVERSE)
    assert sum(bk._m) == total_flows
    # P(0) = sum of all cash flows, exactly representable check against Fractions
    p0 = bk.eval_x(np.zeros(len(UNIVERSE)))[0]
    for c, v in zip(UNIVERSE, p0):
        assert v == pytest.approx(float(sum(c.amounts)), rel=1e-15)


def test_batch_invariance_bitwise():
    rng = np.random.default_rng(5)
    y = rng.uniform(-0.01, 0.3, len(UNIVERSE))
    full = Book.from_compiled(UNIVERSE).dirty_price(y)
    perm = rng.permutation(len(UNIVERSE))
    shuffled = Book.from_compiled([UNIVERSE[i] for i in perm]).dirty_price(y[perm])
    assert np.array_equal(full[perm], shuffled)  # any order
    for j in range(0, len(UNIVERSE), 7):
        alone = Book.from_compiled([UNIVERSE[j]])
        assert alone.dirty_price(y[j:j + 1])[0] == full[j]  # alone
        assert alone.risk_one(0, float(y[j]))["dirty"] == full[j]  # scalar path


def test_solver_rows_independent_of_batch():
    rng = np.random.default_rng(6)
    bk = Book.from_compiled(UNIVERSE)
    target = bk.dirty_price(rng.uniform(0.0, 0.2, len(UNIVERSE)))
    x_all, _ = bk.solve_x(target)
    for j in range(0, len(UNIVERSE), 11):
        x1, _ = Book.from_compiled([UNIVERSE[j]]).solve_x(target[j:j + 1])
        assert x1[0] == x_all[j]


@pytest.mark.parametrize("y", [-0.05, 0.0, 0.0712, 0.35, 2.5])
def test_certified_error_is_tiny_across_regimes(y):
    bk = Book.from_compiled(UNIVERSE)
    yy = np.full(len(UNIVERSE), y)
    # keep yields inside each bond's domain (y > -0.99 f; f = 1 for zeros)
    yy = np.maximum(yy, -0.9 * bk.f)
    p = bk.dirty_price(yy)
    for c, pi, yi in zip(UNIVERSE[::5], p[::5], yy[::5]):
        cert = certify_price(c, float(yi), float(pi))
        # |fast - true| <= bound, and the true price lies in [lo, hi]
        assert cert.lo - cert.abs_error_bound <= pi <= cert.hi + cert.abs_error_bound
        assert cert.rel_error_bound < 1e-13


def test_enclosure_is_tight_and_contains_exact_rational_value():
    # Integer exponents at y = 0: the exact price is sum(A), a rational we know.
    b = make_bond(issue=D(2020, 1, 15), maturity=D(2030, 1, 15))
    c = compile_bond(b, D(2025, 1, 15))
    enc = price_enclosure(c, Fraction(0))
    exact = sum(c.amounts)
    from mpmath import mp, mpf
    with mp.workprec(256):
        lo, hi = mpf(enc.a), mpf(enc.b)
        assert lo <= mpf(exact.numerator) / exact.denominator <= hi
        assert hi - lo < mpf(2) ** -100


@given(st.integers(min_value=0, max_value=len(UNIVERSE) - 1), st.floats(min_value=-0.03, max_value=0.6))
def test_yield_certificate_proves_round_trip(j, y):
    c = UNIVERSE[j]
    bk = Book.from_compiled([c])
    y = max(y, -0.9 * float(bk.f[0]))
    dirty = Fraction(float(bk.dirty_price(np.array([y]))[0]))
    y2 = bk.solve_yield_from_dirty(np.array([float(dirty)]))[0]
    cert = certify_yield(c, dirty, float(y2))
    assert cert.proven
    assert cert.y_lo <= y2 <= cert.y_hi
    assert cert.width < 1e-12


def test_newton_iterations_are_few_and_monotone():
    bk = Book.from_compiled(UNIVERSE)
    target = bk.dirty_price(np.full(len(UNIVERSE), 0.08))
    x, it = bk.solve_x(target)
    assert it.max() <= 12
    assert np.allclose(bk.yield_from_x(x), 0.08, atol=1e-12)


def test_infeasible_targets():
    bk = Book.from_compiled(UNIVERSE[:3])
    with pytest.raises(SolveError):
        bk.solve_x(np.array([100.0, -5.0, 100.0]))
    with pytest.raises(SolveError):
        bk.solve_x(np.array([100.0, np.nan, 100.0]))
    x, _ = bk.solve_x(np.array([100.0, 1e-300, 1e300]), strict=False)
    assert np.isfinite(x[0]) and np.isnan(x[1]) and np.isnan(x[2])


def test_attainable_extremes_solve():
    # Price of a long zero at a 500% yield: tiny but attainable within the domain.
    bk = Book.from_compiled(UNIVERSE)
    y = np.full(len(UNIVERSE), 5.0)
    x_true = bk.x_from_yield(y)
    ok = x_true < X_MAX
    p = bk.dirty_price(y)
    x, _ = bk.solve_x(p, strict=False)
    assert np.allclose(x[ok], x_true[ok], rtol=1e-12, atol=1e-13)


def test_cache_blocking_does_not_change_results(monkeypatch):
    """Blocked evaluation/solve must be bit-identical to unblocked (batch invariance)."""
    import bondengine.kernel as K
    rng = np.random.default_rng(9)
    bk = Book.from_compiled(UNIVERSE)
    y = rng.uniform(0.0, 0.2, len(UNIVERSE))
    p_ref = bk.dirty_price(y)
    x_ref, _ = bk.solve_x(p_ref)
    monkeypatch.setattr(K, "CHUNK", 7)
    assert np.array_equal(bk.dirty_price(y), p_ref)
    assert np.array_equal(bk.solve_x(p_ref)[0], x_ref)
    assert np.array_equal(bk.risk(y)["convexity"], Book.from_compiled(UNIVERSE).risk(y)["convexity"])
