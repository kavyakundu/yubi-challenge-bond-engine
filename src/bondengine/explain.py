"""Explainable P&L: exact Shapley attribution of a bond's price move.

The usual desk "P&L explain" is a waterfall: apply the market changes one at
a time in a fixed order and book each step's price change to that factor.
Its answer depends on the order -- interaction terms (e.g. curve x time:
the same curve shift matters less once the bond is shorter) are silently
dumped on whichever factor goes second.

This is the attribution problem that SHAP solves for ML models, so we use the
same tool. Each factor i receives its Shapley value

    phi_i = sum_{S subset N \\ {i}} |S|! (n-|S|-1)! / n! * [v(S + i) - v(S)]

where v(S) is the full-revaluation value with only factors S moved. With a
handful of factors the 2^n revaluations are cheap, and the values are exact
(no sampling). The weights are rationals and the revaluations are floats
(exact dyadic rationals), so we accumulate in ``Fraction``: the efficiency
axiom sum(phi) == v(N) - v(empty) then holds *exactly*, not to a tolerance.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from fractions import Fraction
from itertools import combinations
from math import factorial
from typing import Callable, Hashable, Sequence

import numpy as np

from .compile import compile_bond
from .curve import CurveBook, ZeroCurve
from .instruments import Bond


def shapley(factors: Sequence[Hashable], value: Callable[[frozenset], float]) -> dict[Hashable, Fraction]:
    n = len(factors)
    cache: dict[frozenset, Fraction] = {}

    def v(s: frozenset) -> Fraction:
        if s not in cache:
            cache[s] = Fraction(value(s))
        return cache[s]

    out: dict[Hashable, Fraction] = {}
    for i in factors:
        others = [f for f in factors if f != i]
        total = Fraction(0)
        for r in range(n):
            w = Fraction(factorial(r) * factorial(n - r - 1), factorial(n))
            for combo in combinations(others, r):
                s = frozenset(combo)
                total += w * (v(s | {i}) - v(s))
        out[i] = total
    return out


def waterfall(factors: Sequence[Hashable], value: Callable[[frozenset], float]) -> dict[Hashable, float]:
    out, s = {}, frozenset()
    base = value(s)
    for f in factors:
        s2 = s | {f}
        nxt = value(s2)
        out[f] = nxt - base
        s, base = s2, nxt
    return out


DEFAULT_BUCKETS = {"curve_0-2y": (0.0, 2.0), "curve_2-10y": (2.0, 10.0), "curve_10y+": (10.0, float("inf"))}


@dataclass(frozen=True)
class Attribution:
    bond_id: str
    v0: float
    v1: float
    shapley: dict[str, float]
    waterfalls: dict[str, dict[str, float]]

    @property
    def total(self) -> float:
        return self.v1 - self.v0


def explain_bond(
    bond: Bond,
    t0: date,
    t1: date,
    curve0: ZeroCurve,
    curve1: ZeroCurve,
    spread0: float,
    spread1: float,
    buckets: dict[str, tuple[float, float]] | None = None,
) -> Attribution:
    """Attribute total return (dirty price + coupons received) from t0 to t1.

    Factors: ``time`` (carry + roll-down + coupons), one factor per curve
    bucket, and ``spread``. Curves are quoted on time-to-maturity, so moving
    the date while holding the curve fixed is the roll-down scenario.
    """
    if not np.array_equal(curve0.times, curve1.times):
        raise ValueError("curves must share node tenors for bucketed attribution")
    if t1 < t0:
        raise ValueError("t1 must not precede t0")
    buckets = buckets or DEFAULT_BUCKETS
    node_bucket = {}
    for name, (a, b) in buckets.items():
        for j, t in enumerate(curve0.times):
            if a <= t < b:
                node_bucket[j] = name
    factors = ["time", *buckets.keys(), "spread"]

    c0 = compile_bond(bond, t0)
    c1 = compile_bond(bond, t1) if t1 > t0 else c0
    received = sum(float(a) for a, d in zip(c0.amounts, c0.accrual_ends) if d <= t1)
    books = {False: CurveBook.from_compiled([c0]), True: CurveBook.from_compiled([c1])}

    def value(s: frozenset) -> float:
        rates = np.array([curve1.rates[j] if node_bucket.get(j) in s else curve0.rates[j]
                          for j in range(len(curve0.times))])
        curve = curve0.with_rates(rates)
        moved = "time" in s
        sp = spread1 if "spread" in s else spread0
        pv = float(books[moved].dirty(curve, sp)[0])
        return pv + (received if moved else 0.0)

    phi = shapley(factors, value)
    orders = {"time-first": factors, "time-last": [*factors[1:], "time"]}
    return Attribution(
        bond.id,
        value(frozenset()),
        value(frozenset(factors)),
        {k: float(v) for k, v in phi.items()},
        {name: waterfall(o, value) for name, o in orders.items()},
    )
