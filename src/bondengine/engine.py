"""End-to-end pipeline: ingest -> validate -> compile -> price -> certify -> explain -> report."""

from __future__ import annotations

import csv
import json
import math
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from fractions import Fraction
from pathlib import Path

import numpy as np

from .certify import certify_price, certify_yield
from .compile import Compiled, Measure, SettlementError, compile_bond
from .curve import CurveBook, bootstrap
from .explain import explain_bond
from .instruments import Bond, load_bonds
from .kernel import Book
from .marketdata import QuoteKind, Reject, Rejection, load_curve_csv, parse_quotes, validate


class NoValidQuotes(ValueError):
    pass


def _write_rejects(out_dir: Path, rejects: list[Rejection]) -> None:
    with open(out_dir / "rejects.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["line", "bond_id", "reason", "detail"])
        for r in sorted(rejects, key=lambda r: r.line):
            w.writerow([r.line, r.bond_id, r.reason.value, r.detail])


@dataclass
class Timer:
    laps: dict[str, float] = field(default_factory=dict)

    def lap(self, name: str, t0: float) -> float:
        t = time.perf_counter()
        self.laps[name] = round((t - t0) * 1000, 3)
        return t


def run_pipeline(bonds_path: Path, quotes_path: Path, curve_path: Path, as_of: datetime,
                 out_dir: Path, certify_n: int | None = None, explain_n: int = 6) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    tm = Timer()
    t = time.perf_counter()

    bonds = load_bonds(bonds_path)
    by_id = {b.id: b for b in bonds}
    quotes, rejects = parse_quotes(quotes_path)
    tenors, par = load_curve_csv(curve_path)
    t = tm.lap("load", t)

    latest, more = validate(quotes, by_id, as_of)
    rejects += more
    t = tm.lap("validate", t)

    accepted: list[tuple[Bond, Compiled, Compiled]] = []
    for bid, q in latest.items():
        b = by_id[bid]
        try:
            s = b.settlement_date(as_of.date())
            accepted.append((b, compile_bond(b, s), compile_bond(b, s, Measure.XIRR)))
        except SettlementError as e:
            rejects.append(Rejection(q.line, bid, Reject.MATURED, str(e)))
    accepted.sort(key=lambda x: x[0].id)
    t = tm.lap("compile", t)
    if not accepted:
        _write_rejects(out_dir, rejects)
        raise NoValidQuotes(f"all {len(quotes)} parsed quotes were rejected; see {out_dir / 'rejects.csv'}")

    street = Book.from_compiled([c for _, c, _ in accepted])
    xirr_book = Book.from_compiled([x for _, _, x in accepted])
    qs = [latest[b.id] for b, _, _ in accepted]
    is_clean = np.array([q.kind is QuoteKind.CLEAN for q in qs])
    qval = np.array([float(q.value) for q in qs])
    t = tm.lap("book_build", t)

    # Clean quotes -> yields (batch Newton); yield quotes -> prices (batch eval).
    y = np.where(is_clean, np.nan, qval)
    # Exact quote + exact accrued, rounded once (not float(q) + float(acc): two roundings).
    dirty_target = np.array([float(q.value + c.accrued) if q.kind is QuoteKind.CLEAN else np.nan
                             for q, (_, c, _) in zip(qs, accepted)])
    if is_clean.any():
        idx = np.nonzero(is_clean)[0]
        x, iters = street.select(idx).solve_x(dirty_target[idx], strict=False)
        y[idx] = street.f[idx] * np.expm1(x)
        newton_iters = iters[np.isfinite(x)]
    else:
        newton_iters = np.array([0])
    t = tm.lap("solve_yields", t)

    bad = ~np.isfinite(y)
    for i in np.nonzero(bad)[0]:
        rejects.append(Rejection(qs[i].line, qs[i].bond_id, Reject.IMPLAUSIBLE_PRICE, "no yield attains this price"))
    keep = np.nonzero(~bad)[0]
    accepted = [accepted[i] for i in keep]
    qs = [qs[i] for i in keep]
    street, xirr_book, y, is_clean = street.select(keep), xirr_book.select(keep), y[keep], is_clean[keep]

    risk = street.risk(y)
    dirty = risk["dirty"]
    t = tm.lap("risk", t)

    # Non-strict: one pathological bond yields NaN for that bond, never aborts the run.
    xirr = xirr_book.yield_from_x(xirr_book.solve_x(dirty, strict=False)[0])
    t = tm.lap("xirr", t)

    curve = bootstrap(tenors, par)
    cb = CurveBook.from_compiled([c for _, c, _ in accepted])
    zs = cb.spread_book(curve).solve_x(dirty, strict=False)[0]
    t = tm.lap("curve_zspread", t)

    zs_ok = np.isfinite(zs)
    node_d = cb.node_deltas(curve, np.nan_to_num(zs))[zs_ok]
    quote_d = cb.quote_deltas(curve, par, spread=np.nan_to_num(zs))[zs_ok]
    t = tm.lap("adjoint_sensitivities", t)

    # ---- certification (proof path) -------------------------------------
    n = len(accepted)
    sel = range(n) if certify_n is None or certify_n >= n else np.linspace(0, n - 1, certify_n).astype(int)
    cert_abs = np.full(n, np.nan)
    ywidth = np.full(n, np.nan)
    cert_fail = 0
    for i in sel:
        _, c, _ = accepted[i]
        pc = certify_price(c, float(y[i]), float(dirty[i]))
        cert_abs[i] = pc.abs_error_bound
        if is_clean[i]:
            yc = certify_yield(c, qs[i].value + c.accrued, float(y[i]))
            ywidth[i] = yc.width
            cert_fail += not yc.proven
    t = tm.lap("certify", t)

    # ---- live invariant checks on the production run --------------------
    inv = {
        "xirr_reprices_dirty": float(np.nanmax(np.abs(xirr_book.dirty_price(np.nan_to_num(xirr)) - dirty) / dirty
                                               * np.where(np.isfinite(xirr), 1, np.nan), initial=0.0)),
        "z_spread_reprices_dirty": float(np.nanmax(np.abs(cb.dirty(curve, np.nan_to_num(zs)) - dirty) / dirty
                                                   * np.where(np.isfinite(zs), 1, np.nan), initial=0.0)),
        "unsolvable_xirr": int((~np.isfinite(xirr)).sum()),
        "unsolvable_z_spread": int((~np.isfinite(zs)).sum()),
        "reprice_matches_clean_quotes": float(np.max(np.abs(risk["clean"][is_clean] - np.array(
            [float(q.value) for q, c in zip(qs, is_clean) if c])), initial=0.0)),
        "positive_duration_and_convexity": bool(np.all(risk["modified_duration"] > 0) and np.all(risk["convexity"] > 0)),
        "yield_certificates_proven": int(np.isfinite(ywidth).sum() - cert_fail),
        "yield_certificates_failed": int(cert_fail),
        "max_certified_abs_price_error": float(np.nanmax(cert_abs)) if np.isfinite(cert_abs).any() else None,
        "max_certified_yield_bracket": float(np.nanmax(ywidth)) if np.isfinite(ywidth).any() else None,
    }
    t = tm.lap("invariants", t)

    # ---- explainability: Shapley P&L for a 30-day scenario ---------------
    rng = np.random.default_rng(11)
    shift = np.array([0.0015, 0.0012, 0.0008, 0.0005, 0.0, -0.0003, -0.0005, -0.0006, -0.0006, -0.0007])
    shift = shift[: len(curve.times)] if len(shift) >= len(curve.times) else np.resize(shift, len(curve.times))
    curve1 = curve.with_rates(curve.rates + shift)
    explanations = []
    cand = [i for i, (b, c, _) in enumerate(accepted) if (b.maturity - c.settle).days > 400 and np.isfinite(zs[i])]
    for i in rng.choice(cand, size=min(explain_n, len(cand)), replace=False) if cand else []:
        b, c, _ = accepted[int(i)]
        s1 = float(zs[i]) + 0.0010
        try:
            a = explain_bond(b, c.settle, c.settle + timedelta(days=30), curve, curve1, float(zs[i]), s1)
            explanations.append(a)
        except SettlementError:
            pass
    t = tm.lap("explain", t)

    # ---- outputs -----------------------------------------------------------
    with open(out_dir / "results.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["bond_id", "settle", "quote_kind", "quote", "clean", "dirty", "accrued", "yield_pct",
                    "xirr_pct", "z_spread_bp", "mod_duration", "macaulay_duration", "convexity", "dv01",
                    "yield_elasticity", "certified_abs_err", "yield_bracket"])
        for i, (b, c, _) in enumerate(accepted):
            w.writerow([b.id, c.settle.isoformat(), qs[i].kind.value, f"{float(qs[i].value) * (100 if not is_clean[i] else 1):.6f}",
                        f"{risk['clean'][i]:.10f}", f"{dirty[i]:.10f}", f"{street.accrued[i]:.10f}",
                        f"{100 * y[i]:.10f}", f"{100 * xirr[i]:.10f}", f"{1e4 * zs[i]:.6f}",
                        f"{risk['modified_duration'][i]:.8f}", f"{risk['macaulay_duration'][i]:.8f}",
                        f"{risk['convexity'][i]:.6f}", f"{risk['dv01'][i]:.10f}", f"{risk['yield_elasticity'][i]:.8f}",
                        "" if math.isnan(cert_abs[i]) else f"{cert_abs[i]:.3e}",
                        "" if math.isnan(ywidth[i]) else f"{ywidth[i]:.3e}"])
    _write_rejects(out_dir, rejects)
    from .receipts import PricedRecord, write_receipts
    t = time.perf_counter()
    head = write_receipts(out_dir / "receipts.jsonl", (
        PricedRecord(b, c.settle, Measure.STREET, qs[i].kind.value, qs[i].value, float(y[i]), float(dirty[i]),
                     None if math.isnan(cert_abs[i]) else float(cert_abs[i]))
        for i, (b, c, _) in enumerate(accepted)), as_of.isoformat())
    tm.lap("receipts", t)

    reasons: dict[str, int] = {}
    for r in rejects:
        reasons[r.reason.value] = reasons.get(r.reason.value, 0) + 1
    portfolio_node = node_d.sum(axis=0) * 1e-4  # per 1bp, sum over the book (100 face each)
    portfolio_quote = quote_d.sum(axis=0) * 1e-4
    summary = {
        "as_of": as_of.isoformat(),
        "bonds_in_universe": len(bonds),
        "quotes_read": len(quotes) + sum(1 for r in rejects if r.reason is Reject.MALFORMED),
        "bonds_priced": len(accepted),
        "rejections": reasons,
        "newton_iterations": {"mean": float(np.mean(newton_iters)) if newton_iters.size else 0.0,
                              "max": int(np.max(newton_iters, initial=0))},
        "invariants": inv,
        "curve": {"tenors": list(map(float, curve.times)), "zero_rates_pct": [round(100 * r, 6) for r in curve.rates]},
        "portfolio_bp_sensitivity": {
            "to_zero_nodes": {f"{t:g}y": round(float(v), 6) for t, v in zip(curve.times, portfolio_node)},
            "to_par_quotes": {f"{t:g}y": round(float(v), 6) for t, v in zip(curve.times, portfolio_quote)},
        },
        "explain": [{"bond": a.bond_id, "total": a.total, "shapley": a.shapley, "waterfalls": a.waterfalls}
                    for a in explanations],
        "receipts": {"file": "receipts.jsonl", "count": len(accepted), "head_hash": head},
        "timings_ms": tm.laps,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    from .report import write_report
    write_report(out_dir / "report.html", summary, accepted, risk, y, curve, explanations)
    return summary
