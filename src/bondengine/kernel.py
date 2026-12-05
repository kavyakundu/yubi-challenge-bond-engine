"""Fast path: vectorised evaluation and inversion of exponential-sum kernels.

    P(x) = sum_i A_i exp(-E_i x)

Design decisions
----------------
* **Ragged, length-sorted, slot-major layout.** Cash flows are stored as
  (K, N) arrays, one column per bond, with columns sorted by number of cash
  flows (descending). Slot k then only touches the contiguous prefix of
  bonds that still have a k-th flow: zero work is spent on padding, and every
  operation is a contiguous SIMD sweep across bonds.

* **Compensated summation (Knuth TwoSum), fixed slot order.** Near-correctly
  rounded sums *and* batch invariance: a bond's result depends only on its
  own flows, accumulated in the same order, so it is bit-identical whether
  priced alone, in a batch of a million, or at any position in the batch.
  (``np.sum`` would not guarantee this -- its pairwise tree depends on length.)
  The single-bond fast path replays exactly the same IEEE operations in
  scalar code, so it is bit-identical to the batch path too.

* **Globally convergent Newton in x-space.** P is strictly decreasing and
  strictly convex in x whenever A >= 0, E > 0 (true for every compiled bond).
  Newton on a convex decreasing function started left of the root climbs
  monotonically to it with no overshoot. The start is *provably* left of the
  root by Jensen's inequality (see ``solve_x``). So: no bracketing, no damping,
  no tolerance knob -- iteration stops at the float fixed point.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from .compile import Compiled

# y > -0.99 f (growth factor above 1%) and below 100x: beyond that is not a market.
X_MIN = float(np.log(0.01))
X_MAX = float(np.log(100.0))
MAX_NEWTON = 200
CHUNK = 16384  # bonds per cache block (accumulators ~128 KiB each)


class SolveError(ValueError):
    pass


class Book:
    """A batch of exp-sum kernels. All public inputs/outputs are in caller order."""

    def __init__(self, ids: list[str], A: np.ndarray, E: np.ndarray, f: np.ndarray, accrued: np.ndarray,
                 nflows: np.ndarray | None = None):
        n = A.shape[1]
        if nflows is None:
            nz = A != 0
            nflows = np.where(nz.any(axis=0), A.shape[0] - np.argmax(nz[::-1], axis=0), 0)
        self.ids = list(ids)
        self.f = np.asarray(f, dtype=float)
        self.accrued = np.asarray(accrued, dtype=float)
        self.nflows = np.asarray(nflows, dtype=np.int64)
        # Internal sorted layout.
        self._order = np.argsort(-self.nflows, kind="stable")
        K = int(self.nflows.max(initial=0))
        self._A = np.ascontiguousarray(A[:K, self._order])
        self._E = np.ascontiguousarray(E[:K, self._order])
        ns = self.nflows[self._order]
        self._m = [int(np.searchsorted(-ns, -k, side="right")) for k in range(1, K + 1)]  # bonds with > k-1 flows
        self._n = n

    # --------------------------------------------------------- constructors
    @classmethod
    def from_compiled(cls, items: Sequence[Compiled]) -> "Book":
        n = len(items)
        k = max((len(c.amounts) for c in items), default=0)
        A = np.zeros((k, n))
        E = np.zeros((k, n))
        nf = np.zeros(n, dtype=np.int64)
        for j, c in enumerate(items):
            m = len(c.amounts)
            A[:m, j] = [float(a) for a in c.amounts]
            E[:m, j] = [float(e) for e in c.exponents]
            nf[j] = m
        f = np.array([float(c.comp_freq) for c in items])
        acc = np.array([float(c.accrued) for c in items])
        return cls([c.bond_id for c in items], A, E, f, acc, nf)

    @classmethod
    def from_arrays(cls, A: np.ndarray, E: np.ndarray, ids: list[str] | None = None) -> "Book":
        n = A.shape[1]
        return cls(ids or [str(i) for i in range(n)], A, E, np.ones(n), np.zeros(n))

    @property
    def A(self) -> np.ndarray:
        out = np.zeros_like(self._A)
        out[:, self._order] = self._A
        return out

    @property
    def E(self) -> np.ndarray:
        out = np.zeros_like(self._E)
        out[:, self._order] = self._E
        return out

    def __len__(self) -> int:
        return self._n

    def select(self, idx: np.ndarray) -> "Book":
        idx = np.asarray(idx)
        pos = np.empty(self._n, dtype=np.int64)
        pos[self._order] = np.arange(self._n)
        cols = pos[idx]
        return Book([self.ids[i] for i in idx], self._A[:, cols], self._E[:, cols], self.f[idx],
                    self.accrued[idx], self.nflows[idx])

    # ------------------------------------------------------ core evaluation
    def _eval_sorted(self, xs: np.ndarray, order: int):
        """Evaluate in blocks of CHUNK bonds so the per-bond accumulators stay in
        cache. Results cannot depend on the blocking: each bond's arithmetic is
        independent of every other bond's (batch invariance)."""
        n = xs.shape[0]
        if n <= CHUNK:
            return self._eval_block(xs, order, 0)
        outs = [np.empty(n) for _ in range(order + 1)]
        for lo in range(0, n, CHUNK):
            hi = min(n, lo + CHUNK)
            res = self._eval_block(xs[lo:hi], order, lo)
            for o, r in zip(outs, res):
                o[lo:hi] = r
        return tuple(outs)

    def _eval_block(self, xs: np.ndarray, order: int, lo: int):
        n = xs.shape[0]
        s = np.zeros(n)
        c = np.zeros(n)
        d1 = np.zeros(n) if order >= 1 else None
        d2 = np.zeros(n) if order >= 2 else None
        term = np.empty(n)
        t = np.empty(n)
        bp = np.empty(n)
        for k, m_all in enumerate(self._m):
            m = min(m_all - lo, n)
            if m <= 0:
                break  # sorted by length: no later slot touches this block
            a, e, x = self._A[k, lo:lo + m], self._E[k, lo:lo + m], xs[:m]
            tm, tt, tb, sm, cm = term[:m], t[:m], bp[:m], s[:m], c[:m]
            np.multiply(e, x, out=tm)
            np.negative(tm, out=tm)
            np.exp(tm, out=tm)
            np.multiply(a, tm, out=tm)
            # TwoSum(s, term): t = s + term, err = (s - (t - bp)) + (term - bp)
            np.add(sm, tm, out=tt)
            np.subtract(tt, sm, out=tb)
            err = (sm - (tt - tb)) + (tm - tb)
            cm += err
            sm[...] = tt
            if order >= 1:
                et = e * tm
                d1[:m] -= et
                if order >= 2:
                    d2[:m] += e * et
        p = s + c
        return (p, d1, d2)[: order + 1]

    def eval_x(self, x: np.ndarray, order: int = 0) -> tuple[np.ndarray, ...]:
        """Return (P, P', P'') in x-space, caller order."""
        x = np.broadcast_to(np.asarray(x, dtype=float), (self._n,))
        res = self._eval_sorted(np.ascontiguousarray(x[self._order]), order)
        outs = []
        for r in res:
            o = np.empty(self._n)
            o[self._order] = r
            outs.append(o)
        return tuple(outs)

    def eval_one(self, j: int, x: float, order: int = 0) -> tuple[float, ...]:
        """Scalar path for one bond: same IEEE operations as the batch path, ~10x lower latency."""
        pos = int(np.nonzero(self._order == j)[0][0])
        m = int(self.nflows[j])
        e = self._E[:m, pos]
        a = self._A[:m, pos]
        tmp = e * x
        np.negative(tmp, out=tmp)
        terms = (a * np.exp(tmp)).tolist()
        es = e.tolist()
        s = c = d1 = d2 = 0.0
        for tm, ek in zip(terms, es):
            tt = s + tm
            tb = tt - s
            c += (s - (tt - tb)) + (tm - tb)
            s = tt
            if order >= 1:
                et = ek * tm
                d1 -= et
                if order >= 2:
                    d2 += ek * et
        return (s + c, d1, d2)[: order + 1]

    def x_from_yield(self, y: np.ndarray) -> np.ndarray:
        return np.log1p(np.asarray(y, dtype=float) / self.f)

    def yield_from_x(self, x: np.ndarray) -> np.ndarray:
        return self.f * np.expm1(x)

    # ----------------------------------------------------------- yield space
    def dirty_price(self, y: np.ndarray) -> np.ndarray:
        return self.eval_x(self.x_from_yield(y))[0]

    def clean_price(self, y: np.ndarray) -> np.ndarray:
        return self.dirty_price(y) - self.accrued

    @staticmethod
    def _risk_from(p, px, pxx, y, f, accrued) -> dict:
        g = f + y  # dx/dy = 1/g, d2x/dy2 = -1/g^2
        dp = px / g
        d2p = (pxx - px) / g**2
        mod = -dp / p
        return {
            "dirty": p,
            "clean": p - accrued,
            "dP_dy": dp,
            "modified_duration": mod,
            "macaulay_duration": mod * (1 + y / f),
            "convexity": d2p / p,
            "dv01": -dp * 1e-4,
            "yield_elasticity": dp * y / p,  # (dP/P)/(dy/y)
        }

    def risk(self, y: np.ndarray) -> dict[str, np.ndarray]:
        """Analytic yield risk: exact derivatives of the kernel, no bumping."""
        y = np.broadcast_to(np.asarray(y, dtype=float), (self._n,))
        p, px, pxx = self.eval_x(self.x_from_yield(y), order=2)
        return self._risk_from(p, px, pxx, y, self.f, self.accrued)

    def risk_one(self, j: int, y: float) -> dict[str, float]:
        f = float(self.f[j])
        x = float(np.log1p(np.float64(y) / f))
        p, px, pxx = self.eval_one(j, x, order=2)
        return self._risk_from(p, px, pxx, y, f, float(self.accrued[j]))

    # ---------------------------------------------------------------- solve
    def solve_x(self, target: np.ndarray, x0: np.ndarray | None = None,
                strict: bool = True) -> tuple[np.ndarray, np.ndarray]:
        """Invert P(x) = target. Returns (x, Newton iterations), caller order.

        Infeasible targets (non-finite, non-positive, or outside the price
        range spanned by the x domain) raise ``SolveError`` when ``strict``;
        otherwise they come back as NaN and the feasible rows are solved.
        """
        target = np.broadcast_to(np.asarray(target, dtype=float), (self._n,))
        o = self._order
        ts = np.ascontiguousarray(target[o])
        n = self._n
        ok = np.isfinite(ts) & (ts > 0)
        safe_t = np.where(ok, ts, 1.0)

        if x0 is None:
            # Jensen start: P(x) >= S exp(-Ebar x) (S = sum A, Ebar = A-weighted
            # mean exponent), so x0 with S exp(-Ebar x0) = target satisfies
            # P(x0) >= target: provably left of the root.
            S = np.zeros(n)
            AE = np.zeros(n)
            for k, m in enumerate(self._m):
                S[:m] += self._A[k, :m]
                AE[:m] += self._A[k, :m] * self._E[k, :m]
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                xs = np.log(S / safe_t) / (AE / S)  # inf => provably beyond X_MAX
        else:
            xs = np.ascontiguousarray(np.broadcast_to(np.asarray(x0, dtype=float), (n,))[o])
        # Jensen start is <= root, so a start beyond the cap proves infeasibility.
        if x0 is None:
            ok &= ~(xs > X_MAX)
        # Below the domain floor: the root is in-domain only if P(X_MIN) >= target.
        low = ~(xs >= X_MIN)
        xs = np.where(low, X_MIN, xs)
        if np.any(low & ok):
            with np.errstate(over="ignore", invalid="ignore"):
                p_floor = self._eval_sorted(np.full(n, X_MIN), 0)[0]
            ok &= ~(low & ~(p_floor >= safe_t))

        iters = np.zeros(n, dtype=np.int64)
        if n <= CHUNK:
            self._newton(xs, safe_t, ok, iters)
        else:
            for lo in range(0, n, CHUNK):
                hi = min(n, lo + CHUNK)
                blk = self._sub_sorted(np.arange(lo, hi))
                xb, okb, itb = xs[lo:hi].copy(), ok[lo:hi].copy(), iters[lo:hi].copy()
                blk._newton(xb, safe_t[lo:hi], okb, itb)
                xs[lo:hi], ok[lo:hi], iters[lo:hi] = xb, okb, itb
        ok &= xs <= X_MAX
        if strict and not np.all(ok):
            raise SolveError(f"{int((~ok).sum())} target(s) outside the attainable price range")
        xs = np.where(ok, xs, np.nan)
        x = np.empty(n)
        x[o] = xs
        it = np.empty(n, dtype=np.int64)
        it[o] = iters
        return x, it

    def _newton(self, xs: np.ndarray, safe_t: np.ndarray, ok: np.ndarray, iters: np.ndarray) -> None:
        """Monotone log-space Newton, in place, on sorted-order arrays."""
        n = self._n
        active = ok.copy()
        # Working set: evaluate the whole (current) book while most rows are
        # active; compact to the active rows once fewer than half remain, so
        # the stragglers' extra iterations don't cost a full sweep each.
        # Row results are unaffected by which set they are evaluated in.
        work, wbook = np.arange(n), self
        for _ in range(MAX_NEWTON):
            act_w = active[work]
            if not act_w.any():
                break
            if act_w.sum() * 2 < work.size:
                work = work[act_w]
                wbook = self._sub_sorted(work)
                act_w = np.ones(work.size, dtype=bool)
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                p, px = wbook._eval_sorted(xs[work], 1)
                # Newton on g(x) = log P(x) - log T. log P is a log-sum-exp of
                # affine functions: convex and decreasing, so the monotone
                # no-overshoot argument still applies, and far-away roots are
                # reached in a few steps (one step for a single cash flow).
                tw = safe_t[work]
                g = np.log1p((p - tw) / tw)
                x_new = xs[work] + g * (p / -px)
            broken = act_w & ~(np.isfinite(p) & (p > 0) & np.isfinite(x_new))
            if broken.any():  # price not representable in float64 along the path
                ok[work[broken]] = False
                active[work[broken]] = False
                act_w = act_w & ~broken
            done = ~(x_new > xs[work]) | (p == tw)
            upd = act_w & ~done
            xs[work[upd]] = x_new[upd]
            iters[work[act_w]] += 1
            active[work[act_w & done]] = False
        if np.any(active):
            raise SolveError("Newton failed to reach its fixed point")

    def _sub_sorted(self, idx_sorted: np.ndarray) -> "Book":
        """Sub-book from *sorted* positions, preserving sorted order (no re-sort)."""
        b = object.__new__(Book)
        b._n = idx_sorted.size
        b._order = np.arange(b._n)
        ns = self.nflows[self._order][idx_sorted]
        b.nflows = ns  # sub-books are already in sorted order (_order = identity)
        K = int(ns.max(initial=0))
        b._A = np.ascontiguousarray(self._A[:K, idx_sorted])
        b._E = np.ascontiguousarray(self._E[:K, idx_sorted])
        b._m = [int(np.searchsorted(-ns, -k, side="right")) for k in range(1, K + 1)]
        return b

    def solve_yield_from_dirty(self, dirty: np.ndarray) -> np.ndarray:
        x, _ = self.solve_x(dirty)
        return self.yield_from_x(x)

    def solve_yield_from_clean(self, clean: np.ndarray) -> np.ndarray:
        return self.solve_yield_from_dirty(np.asarray(clean, dtype=float) + self.accrued)
