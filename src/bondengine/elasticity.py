"""Price elasticity -- both readings of the phrase.

1. **Price/yield elasticity** (the fixed-income meaning): the percentage
   change in price per percentage change in yield, E = (dP/P)/(dy/y) =
   -D_mod * y. Exposed per bond by ``kernel.Book.risk``.

2. **Price elasticity of demand** (the marketplace meaning): on an RFQ
   platform, how fill probability responds to the dealer's markup. We model
   P(fill | m) = sigmoid(a - b m) for markup m (bp of price), fit (a, b) by
   maximum likelihood from RFQ logs, and quote the markup that maximises
   expected revenue m * P(fill | m).

   The optimum satisfies the Lerner condition: demand elasticity
   d ln P(fill) / d ln m = -1 at m*. That is an invariant our tests check.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _sigmoid(z: np.ndarray | float) -> np.ndarray | float:
    return 0.5 * (1 + np.tanh(0.5 * np.asarray(z)))


@dataclass(frozen=True)
class LogisticDemand:
    a: float  # baseline log-odds of a fill at zero markup
    b: float  # markup sensitivity, > 0

    def __post_init__(self) -> None:
        if not self.b > 0:
            raise ValueError("markup sensitivity b must be positive (demand slopes down)")

    def fill_probability(self, m):
        return _sigmoid(self.a - self.b * np.asarray(m, dtype=float))

    def elasticity(self, m):
        """d ln P(fill) / d ln m = -b m (1 - p)."""
        m = np.asarray(m, dtype=float)
        return -self.b * m * (1 - self.fill_probability(m))

    def expected_revenue(self, m):
        return np.asarray(m, dtype=float) * self.fill_probability(m)

    def optimal_markup(self) -> float:
        """Solve h(m) = 1 - b m (1 - p(m)) = 0; h is strictly decreasing on m > 0."""
        lo, hi = 0.0, 1.0
        while 1 - self.b * hi * (1 - float(self.fill_probability(hi))) > 0:
            hi *= 2
            if hi > 1e12:
                raise ValueError("no finite optimal markup")
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if 1 - self.b * mid * (1 - float(self.fill_probability(mid))) > 0:
                lo = mid
            else:
                hi = mid
            if hi - lo <= 1e-15 * max(1.0, hi):
                break
        return 0.5 * (lo + hi)


def fit_logistic_demand(markups: np.ndarray, filled: np.ndarray, iters: int = 50) -> LogisticDemand:
    """Maximum-likelihood fit by Newton/IRLS on (a, b)."""
    m = np.asarray(markups, dtype=float)
    y = np.asarray(filled, dtype=float)
    if m.shape != y.shape or m.size < 2:
        raise ValueError("need matching markups/fills with at least two observations")
    X = np.column_stack([np.ones_like(m), -m])
    beta = np.zeros(2)
    for _ in range(iters):
        p = _sigmoid(X @ beta)
        W = np.maximum(p * (1 - p), 1e-12)
        grad = X.T @ (y - p)
        H = X.T @ (X * W[:, None])
        step = np.linalg.solve(H, grad)
        beta += step
        if np.max(np.abs(step)) < 1e-12:
            break
    return LogisticDemand(float(beta[0]), float(beta[1]))
