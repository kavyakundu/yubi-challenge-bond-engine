"""Zero curves, bootstrapping, and adjoint (AAD-style) sensitivities.

Curve model: continuously-compounded zero rates at node times, linear
interpolation in rate, flat extrapolation. DF(t) = exp(-r(t) t).

Sensitivities are computed in reverse mode, not by bumping:

* **Node deltas** dP/dz_j: each cash flow touches at most two nodes, so the
  gradient of every bond with respect to every node is one sparse
  accumulation -- O(#cash flows), independent of the number of nodes.

* **Market-quote deltas** dP/dq_k: the curve is an *implicit* function of the
  par quotes via the bootstrap residuals G(z, q) = 0. By the implicit
  function theorem dz/dq = -J_z^{-1} J_q, so

        dP/dq = -(J_z^{-T} dP/dz)^T J_q

  i.e. one triangular solve per *portfolio* (the adjoint), instead of one
  full re-bootstrap + reprice per quote (bump-and-revalue). Differentiating
  through the solver this way is exact: it does not depend on how tightly
  the bootstrap's Newton iterations converged.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .compile import Compiled
from .kernel import Book


@dataclass(frozen=True)
class ZeroCurve:
    times: np.ndarray  # strictly increasing, > 0
    rates: np.ndarray  # continuously compounded

    def __post_init__(self) -> None:
        t = np.asarray(self.times, dtype=float)
        if t.ndim != 1 or len(t) == 0 or np.any(t <= 0) or np.any(np.diff(t) <= 0):
            raise ValueError("curve times must be positive and strictly increasing")
        if len(self.rates) != len(t) or not np.all(np.isfinite(self.rates)):
            raise ValueError("curve rates must be finite and match times")

    def weights(self, t: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Interpolation stencil: r(t) = w*z[j] + (1-w)*z[j+1] (j, j+1 clipped)."""
        t = np.asarray(t, dtype=float)
        T = self.times
        j = np.clip(np.searchsorted(T, t, side="right") - 1, 0, len(T) - 1)
        j1 = np.minimum(j + 1, len(T) - 1)
        span = T[j1] - T[j]
        with np.errstate(invalid="ignore", divide="ignore"):
            w = np.where(span > 0, (T[j1] - t) / np.where(span > 0, span, 1.0), 1.0)
        w = np.where(t <= T[0], 1.0, np.where(t >= T[-1], 1.0, w))
        j = np.where(t >= T[-1], len(T) - 1, j)
        j1 = np.where(t >= T[-1], len(T) - 1, j1)
        return j, j1, w

    def rate(self, t: np.ndarray) -> np.ndarray:
        j, j1, w = self.weights(t)
        return w * self.rates[j] + (1 - w) * self.rates[j1]

    def df(self, t: np.ndarray) -> np.ndarray:
        t = np.asarray(t, dtype=float)
        return np.exp(-self.rate(t) * t)

    def with_rates(self, rates: np.ndarray) -> "ZeroCurve":
        return ZeroCurve(self.times, np.asarray(rates, dtype=float))


# ---------------------------------------------------------------- bootstrap
@dataclass(frozen=True)
class ParInstrument:
    tenor: float  # years, multiple of 1/freq
    freq: int

    def schedule(self) -> np.ndarray:
        n = int(round(self.tenor * self.freq))
        if n < 1 or abs(n / self.freq - self.tenor) > 1e-12:
            raise ValueError(f"tenor {self.tenor} is not a multiple of 1/{self.freq}")
        return np.arange(1, n + 1) / self.freq


def _par_residual(curve: ZeroCurve, inst: ParInstrument, q: float) -> float:
    t = inst.schedule()
    df = curve.df(t)
    return q / inst.freq * df.sum() + df[-1] - 1.0


class BootstrapError(ValueError):
    pass


def bootstrap(tenors: Sequence[float], par_yields: Sequence[float], freq: int = 2) -> ZeroCurve:
    """Sequential bootstrap: node j is solved so par instrument j prices at 100.

    While node j is solved, only nodes <= j affect instrument j, and its
    residual g(r) = PV(r) - 1 is strictly decreasing in r. We bracket the root
    and run Newton safeguarded by bisection, so every node either converges to
    full precision or raises ``BootstrapError`` (e.g. a quote set implying a
    negative forward discount factor -- an arbitrage, not a curve).
    """
    tenors = np.asarray(tenors, dtype=float)
    q = np.asarray(par_yields, dtype=float)
    if len(tenors) != len(q) or len(q) == 0 or np.any(np.diff(tenors) <= 0):
        raise ValueError("tenors must be strictly increasing and match quotes")
    if not np.all(np.isfinite(q)):
        raise ValueError("par quotes must be finite")
    z = np.zeros(len(tenors))
    for j, t_j in enumerate(tenors):
        inst = ParInstrument(float(t_j), freq)

        def g(r: float) -> float:
            z[j:] = r
            return _par_residual(ZeroCurve(tenors, z), inst, q[j])

        lo, hi = -0.5, 0.5
        while g(lo) <= 0:
            lo -= 1.0
            if lo < -5:
                raise BootstrapError(f"no zero rate reprices the {t_j:g}y quote")
        while g(hi) >= 0:
            hi += 1.0
            if hi > 5:
                raise BootstrapError(f"no zero rate reprices the {t_j:g}y quote (arbitrage in inputs)")
        r = min(max(np.log1p(q[j] / freq) * freq, lo), hi)
        for _ in range(200):
            gr = g(r)
            if gr == 0:
                break
            if gr > 0:
                lo = r
            else:
                hi = r
            h = 1e-7
            d = (g(r + h) - g(r - h)) / (2 * h)
            r_new = r - gr / d if d < 0 else 0.5 * (lo + hi)
            if not (lo < r_new < hi):
                r_new = 0.5 * (lo + hi)
            if abs(r_new - r) <= 4e-16 * max(1.0, abs(r)) or hi - lo <= 4e-16:
                r = r_new
                break
            r = r_new
        else:
            raise BootstrapError(f"bootstrap did not converge at {t_j:g}y")
        z[j:] = r
    return ZeroCurve(tenors, z.copy())


def bootstrap_jacobians(curve: ZeroCurve, par_yields: Sequence[float], freq: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """J_z = dG/dz (n x n, lower-triangular-ish), J_q = dG/dq (diagonal)."""
    q = np.asarray(par_yields, dtype=float)
    n = len(curve.times)
    Jz = np.zeros((n, n))
    Jq = np.zeros(n)
    for k in range(n):
        inst = ParInstrument(float(curve.times[k]), freq)
        t = inst.schedule()
        df = curve.df(t)
        cf = np.full(len(t), q[k] / freq)
        cf[-1] += 1.0
        g = -t * df * cf
        j, j1, w = curve.weights(t)
        np.add.at(Jz[k], j, g * w)
        np.add.at(Jz[k], j1, g * (1 - w))
        Jq[k] = df.sum() / freq
    return Jz, np.diag(Jq)


# ----------------------------------------------------- bonds on the curve
@dataclass
class CurveBook:
    """Bonds discounted on a zero curve plus a per-bond Z-spread."""

    ids: list[str]
    A: np.ndarray  # (K, N) amounts per 100
    T: np.ndarray  # (K, N) ACT/365F times (0 for padding)

    @classmethod
    def from_compiled(cls, items: Sequence[Compiled]) -> "CurveBook":
        n = len(items)
        k = max((len(c.amounts) for c in items), default=0)
        A = np.zeros((k, n))
        T = np.zeros((k, n))
        for i, c in enumerate(items):
            m = len(c.amounts)
            A[:m, i] = [float(a) for a in c.amounts]
            T[:m, i] = [float(t) for t in c.times]
        return cls([c.bond_id for c in items], A, T)

    def discounted(self, curve: ZeroCurve) -> np.ndarray:
        return self.A * curve.df(self.T)

    def spread_book(self, curve: ZeroCurve) -> Book:
        """Z-spread pricing is an exp-sum kernel in x = s: reuse the fast solver."""
        return Book.from_arrays(self.discounted(curve), self.T, self.ids)

    def dirty(self, curve: ZeroCurve, spread: np.ndarray | float = 0.0) -> np.ndarray:
        s = np.broadcast_to(np.asarray(spread, dtype=float), (self.A.shape[1],))
        return self.spread_book(curve).eval_x(s)[0]

    def z_spread(self, curve: ZeroCurve, dirty: np.ndarray) -> np.ndarray:
        x, _ = self.spread_book(curve).solve_x(np.asarray(dirty, dtype=float))
        return x

    def node_deltas(self, curve: ZeroCurve, spread: np.ndarray | float = 0.0) -> np.ndarray:
        """dP_i/dz_j for every bond i and node j, shape (N, n_nodes), reverse mode."""
        s = np.broadcast_to(np.asarray(spread, dtype=float), (self.A.shape[1],))
        pv = self.A * curve.df(self.T) * np.exp(-s * self.T)  # (K, N)
        g = -self.T * pv  # dPV/dr(t) for each flow
        j, j1, w = curve.weights(self.T)
        n_nodes = len(curve.times)
        nb = self.A.shape[1]
        cols = np.broadcast_to(np.arange(nb), self.A.shape)
        # Scatter-add each flow's gradient onto its two interpolation nodes.
        # bincount is a single pass (np.add.at is ~10x slower for this).
        flat = np.concatenate([(cols * n_nodes + j).ravel(), (cols * n_nodes + j1).ravel()])
        wts = np.concatenate([(g * w).ravel(), (g * (1 - w)).ravel()])
        return np.bincount(flat, weights=wts, minlength=nb * n_nodes).reshape(nb, n_nodes)

    def spread_delta(self, curve: ZeroCurve, spread: np.ndarray | float = 0.0) -> np.ndarray:
        s = np.broadcast_to(np.asarray(spread, dtype=float), (self.A.shape[1],))
        return (-self.T * self.A * curve.df(self.T) * np.exp(-s * self.T)).sum(axis=0)

    def quote_deltas(self, curve: ZeroCurve, par_yields: Sequence[float], freq: int = 2,
                     spread: np.ndarray | float = 0.0) -> np.ndarray:
        """dP_i/dq_k through the bootstrap via one adjoint solve for the whole book."""
        Jz, Jq = bootstrap_jacobians(curve, par_yields, freq)
        dPdz = self.node_deltas(curve, spread)  # (N, n)
        lam = np.linalg.solve(Jz.T, dPdz.T)  # (n, N)
        return -(Jq.T @ lam).T
