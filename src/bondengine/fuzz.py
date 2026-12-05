"""Evolutionary adversarial fuzzer: the engine attacks itself.

Random testing finds the bugs that are common; the dangerous ones live in
corners (Feb-29 maturities, month-end rolls, monthly coupons on 100-year
bonds, yields near the domain edge, settlement one day before a coupon
inside an ex-coupon window ...). The fuzzer *evolves* term sheets toward
those corners: each individual is scored by how close it pushes the engine
to violating an invariant (e.g. the proven fast-path error relative to its
budget), and the fittest are mutated. Anything that actually breaks an
invariant is recorded with a reproducible term sheet; the worst survivors
are written to ``hall_of_shame.json`` and promoted to regression tests.
"""

from __future__ import annotations

import json
import math
import random
import time
import traceback
from dataclasses import dataclass, field
from datetime import date, timedelta
from fractions import Fraction
from pathlib import Path

import numpy as np

from .certify import certify_price, certify_yield
from .compile import SettlementError, compile_bond
from .instruments import TermSheetError, bond_from_dict
from .kernel import Book, SolveError
from .schedule import ScheduleError

DAYCOUNTS = ["ACT/365F", "ACT/360", "ACT/ACT-ISDA", "ACT/ACT-ICMA", "30/360", "30E/360"]
FREQS = [0, 1, 2, 4, 12]
STUBS = ["short_first", "long_first", "short_final", "long_final"]

# Invariant budgets. The price budget is relative to the price; it is generous
# versus what we observe (~1e-15) so a hit is a genuine regression.
PRICE_REL_BUDGET = 1e-12


@dataclass
class Genome:
    issue_ord: int
    tenor_days: int
    settle_frac: float
    freq: int
    daycount: str
    coupon_bp: int
    eom: bool
    stub: str
    ex_days: int
    yield_bp: int
    month_end_maturity: bool = False

    def to_sheet(self) -> tuple[dict, date]:
        issue = date.fromordinal(self.issue_ord)
        mat = issue + timedelta(days=self.tenor_days)
        if self.month_end_maturity:
            nxt = date(mat.year + (mat.month == 12), mat.month % 12 + 1, 1)
            mat = nxt - timedelta(days=1)
            if mat <= issue:
                mat = issue + timedelta(days=31)
        sheet = {"id": "FUZZ", "issue": issue, "maturity": mat, "frequency": self.freq,
                 "daycount": self.daycount, "coupon": str(Fraction(self.coupon_bp, 100)) if self.freq else "0",
                 "eom": self.eom, "stub": self.stub, "ex_coupon_days": self.ex_days}
        settle = issue + timedelta(days=int(self.settle_frac * (mat - issue).days))
        return sheet, settle


def _random_genome(rng: random.Random) -> Genome:
    base = date(2000, 1, 1).toordinal()
    return Genome(
        issue_ord=base + rng.randint(0, 40 * 365),
        tenor_days=rng.choice([rng.randint(2, 400), rng.randint(400, 40 * 365), rng.randint(40 * 365, 100 * 365)]),
        settle_frac=rng.random(),
        freq=rng.choice(FREQS),
        daycount=rng.choice(DAYCOUNTS),
        coupon_bp=rng.choice([0, 1, rng.randint(1, 2000), rng.randint(2000, 9000)]),
        eom=rng.random() < 0.3,
        stub=rng.choice(STUBS),
        ex_days=rng.choice([0, 0, 0, rng.randint(1, 40)]),
        yield_bp=rng.choice([rng.randint(-300, 3000), rng.randint(-4000, 30000)]),
        month_end_maturity=rng.random() < 0.3,
    )


def _mutate(g: Genome, rng: random.Random) -> Genome:
    d = dict(g.__dict__)
    for _ in range(rng.randint(1, 3)):
        k = rng.choice(list(d))
        if k == "issue_ord":
            d[k] += rng.choice([-1, 1, -365, 365, rng.randint(-60, 60)])
        elif k == "tenor_days":
            d[k] = max(1, int(d[k] * rng.uniform(0.5, 2.0)) + rng.randint(-3, 3))
        elif k == "settle_frac":
            d[k] = min(0.999999, max(0.0, d[k] + rng.gauss(0, 0.05)))
        elif k == "yield_bp":
            d[k] = int(d[k] * rng.uniform(0.5, 1.5)) + rng.randint(-50, 50)
        elif k == "coupon_bp":
            d[k] = max(0, int(d[k] * rng.uniform(0.5, 1.5)) + rng.randint(-10, 10))
        elif k == "ex_days":
            d[k] = max(0, d[k] + rng.randint(-5, 5))
        elif k == "freq":
            d[k] = rng.choice(FREQS)
        elif k == "daycount":
            d[k] = rng.choice(DAYCOUNTS)
        elif k == "stub":
            d[k] = rng.choice(STUBS)
        else:
            d[k] = not d[k]
    return Genome(**d)


@dataclass
class Evaluation:
    genome: Genome
    status: str  # "ok" | "rejected" | "violation"
    score: float = -math.inf
    metrics: dict = field(default_factory=dict)
    violations: list = field(default_factory=list)
    compiled: object = None
    y: float = 0.0
    dirty: float = 0.0


def evaluate(g: Genome) -> Evaluation:
    sheet, settle = g.to_sheet()
    try:
        bond = bond_from_dict(sheet)
        periods = bond.periods
        c = compile_bond(bond, settle)
    except (TermSheetError, ScheduleError, SettlementError) as e:
        return Evaluation(g, "rejected", metrics={"reason": type(e).__name__})
    except Exception:  # anything else escaping the conventions layer is a bug
        return Evaluation(g, "violation", score=math.inf, violations=[{"crash": traceback.format_exc(limit=3)}])

    v = []
    # Schedule invariants
    if periods[0].start != bond.issue or periods[-1].end != bond.maturity:
        v.append("schedule does not span issue..maturity")
    for a, b in zip(periods, periods[1:]):
        if a.end != b.start or not a.end > a.start:
            v.append("schedule periods not contiguous/increasing")
            break
    # Accrued bounded by the current coupon
    k = next(i for i, cf in enumerate(bond.cashflows) if cf.accrual_end > settle)
    if abs(c.accrued) > bond.cashflows[k].coupon * 100 / bond.face + Fraction(1, 10**12):
        v.append("accrued exceeds current coupon")

    f = c.comp_freq
    y = g.yield_bp / 1e4
    if y <= -0.9 * f:
        y = -0.9 * f + 1e-3
    bk = Book.from_compiled([c])
    with np.errstate(over="ignore", invalid="ignore"):
        p = float(bk.dirty_price(np.array([y]))[0])
    if not (math.isfinite(p) and p > 0):
        return Evaluation(g, "rejected", metrics={"reason": "price overflow/underflow at extreme yield"})
    cert = certify_price(c, y, p)
    rel = cert.rel_error_bound
    if rel > PRICE_REL_BUDGET:
        v.append(f"fast-path error {rel:.2e} exceeds budget {PRICE_REL_BUDGET:.0e}")
    # Monotonicity in yield
    pp = [bk.risk_one(0, y - 1e-4)["dirty"], bk.risk_one(0, y + 1e-4)["dirty"]]
    if not (pp[0] > p > pp[1]):
        v.append("price not strictly decreasing in yield")
    # Round trip with a *proven* yield bracket
    try:
        y2 = float(bk.solve_yield_from_dirty(np.array([p]))[0])
        yc = certify_yield(c, Fraction(p), y2)
        if not yc.proven:
            v.append("yield certificate failed")
        ybr = yc.width / max(abs(y2), 1e-3)
    except SolveError as e:
        return Evaluation(g, "rejected", metrics={"reason": f"SolveError: {e}"})
    score = math.log10(max(rel, 1e-300)) - math.log10(PRICE_REL_BUDGET) + 0.25 * math.log10(max(ybr, 1e-300)) / 4
    return Evaluation(g, "violation" if v else "ok", score=score if not v else math.inf,
                      metrics={"rel_err_bound": rel, "yield_bracket_rel": ybr, "n_flows": len(c.amounts),
                               "yield": y, "dirty": p},
                      violations=v, compiled=c, y=y, dirty=p)


def _batch_invariance(evals: list[Evaluation], rng: random.Random) -> list[str]:
    ok = [e for e in evals if e.compiled is not None]
    if len(ok) < 2:
        return []
    order = list(range(len(ok)))
    rng.shuffle(order)
    book = Book.from_compiled([ok[i].compiled for i in order])
    prices = book.dirty_price(np.array([ok[i].y for i in order]))
    bad = []
    for pos, i in enumerate(order):
        if prices[pos] != ok[i].dirty:  # bitwise
            bad.append(f"batch invariance broken for genome {ok[i].genome}")
    return bad


def run_fuzz(generations: int = 40, population: int = 64, seed: int = 1,
             out_path: Path | None = None, time_budget: float = 600.0) -> dict:
    rng = random.Random(seed)
    t0 = time.perf_counter()
    pop = [_random_genome(rng) for _ in range(population)]
    hall: list[Evaluation] = []
    violations: list[dict] = []
    counts = {"evaluated": 0, "ok": 0, "rejected_cleanly": 0}
    gen = 0
    for gen in range(generations):
        evals = [evaluate(g) for g in pop]
        counts["evaluated"] += len(evals)
        for e in evals:
            if e.status == "ok":
                counts["ok"] += 1
            elif e.status == "rejected":
                counts["rejected_cleanly"] += 1
            else:
                violations.append({"genome": e.genome.__dict__, "violations": e.violations})
        for msg in _batch_invariance(evals, rng):
            violations.append({"violations": [msg]})
        scored = sorted((e for e in evals if e.status == "ok"), key=lambda e: e.score, reverse=True)
        uniq = {json.dumps(e.genome.__dict__, sort_keys=True): e for e in hall + scored[:5]}
        hall = sorted(uniq.values(), key=lambda e: e.score, reverse=True)[:10]
        elite = [e.genome for e in scored[: max(4, population // 4)]] or [_random_genome(rng)]
        pop = [_mutate(rng.choice(elite), rng) for _ in range(population * 3 // 4)]
        pop += [_random_genome(rng) for _ in range(population - len(pop))]
        if time.perf_counter() - t0 > time_budget:
            break

    def sheet_json(g: Genome) -> dict:
        s, settle = g.to_sheet()
        return {**{k: (v.isoformat() if isinstance(v, date) else v) for k, v in s.items()},
                "settle": settle.isoformat(), "yield_pct": g.yield_bp / 100}

    report = {
        "summary": {
            "generations": gen + 1,
            **counts,
            "invariant_violations": len(violations),
            "worst_rel_price_error_bound": max((e.metrics["rel_err_bound"] for e in hall), default=None),
            "budget": PRICE_REL_BUDGET,
            "seconds": round(time.perf_counter() - t0, 2),
        },
        "hall_of_shame": [{"score": e.score, **e.metrics, "term_sheet": sheet_json(e.genome), "genome": e.genome.__dict__}
                          for e in hall],
        "violations": violations[:50],
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return report
