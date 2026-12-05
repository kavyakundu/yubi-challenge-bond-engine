"""Benchmarks: throughput, latency percentiles, adjoint vs bump-and-revalue."""

from __future__ import annotations

import json
import os
import platform
import random
import time
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from .certify import certify_price
from .compile import compile_bond
from .curve import CurveBook, bootstrap
from .instruments import bond_from_dict
from .kernel import Book


def _universe(n: int, seed: int = 3):
    rng = random.Random(seed)
    settle = date(2026, 12, 7)
    out = []
    while len(out) < n:
        issue = date(rng.randint(2010, 2026), rng.randint(1, 12), rng.randint(1, 28))
        if issue >= settle:
            continue
        mat = issue + timedelta(days=rng.randint(800, 30 * 365))
        if mat <= settle + timedelta(days=30):
            continue
        b = bond_from_dict({"id": f"B{len(out)}", "preset": rng.choice(["IN_GSEC", "IN_CORP", "US_TREASURY"]),
                            "issue": issue, "maturity": mat, "coupon": f"{rng.uniform(4, 10):.2f}"})
        out.append(b)
    return out, settle


def _tile(book: Book, n: int) -> Book:
    reps = int(np.ceil(n / len(book)))
    idx = np.tile(np.arange(len(book)), reps)[:n]
    return book.select(idx)


def _pct(xs) -> dict:
    a = np.asarray(xs) * 1e6
    return {"p50_us": round(float(np.percentile(a, 50)), 2), "p99_us": round(float(np.percentile(a, 99)), 2),
            "max_us": round(float(a.max()), 2)}


def run_bench(quick: bool = False, out_path: Path | None = None) -> dict:
    res: dict = {"env": {"python": platform.python_version(), "numpy": np.__version__,
                         "machine": platform.machine(), "processor": platform.processor() or "unknown",
                         "cpus": os.cpu_count(), "threads": "single-threaded numpy kernels"}}
    n_compile = 500 if quick else 3000
    bonds, settle = _universe(n_compile)

    t = time.perf_counter()
    comp = [compile_bond(b, settle) for b in bonds]
    dt = time.perf_counter() - t
    res["compile"] = {"bonds": n_compile, "bonds_per_sec": round(n_compile / dt), "note": "exact rational, once per bond per settle date"}

    base = Book.from_compiled(comp)
    rng = np.random.default_rng(0)
    sizes = [10_000, 100_000] if quick else [10_000, 100_000, 1_000_000]
    res["batch_price"] = {}
    res["batch_yield_solve"] = {}
    for n in sizes:
        bk = _tile(base, n)
        y = rng.uniform(0.04, 0.10, n)
        bk.dirty_price(y)  # warm
        t = time.perf_counter()
        p = bk.dirty_price(y)
        dt = time.perf_counter() - t
        res["batch_price"][str(n)] = {"ms": round(dt * 1e3, 2), "bonds_per_sec": round(n / dt)}
        t = time.perf_counter()
        x, it = bk.solve_x(p)
        dt = time.perf_counter() - t
        y2 = bk.yield_from_x(x)
        res["batch_yield_solve"][str(n)] = {"ms": round(dt * 1e3, 2), "bonds_per_sec": round(n / dt),
                                            "mean_newton_iters": round(float(it.mean()), 2),
                                            "max_abs_yield_roundtrip_err": float(np.max(np.abs(y2 - y)))}

    # Single-bond latency (hot path: prebuilt book) and cold path (compile + price)
    singles = [Book.from_compiled([c]) for c in comp[:200]]
    lat_hot, lat_cold = [], []
    reps = 2000 if quick else 10000
    for k in range(reps):
        bk = singles[k % len(singles)]
        t = time.perf_counter()
        bk.risk_one(0, 0.07)
        lat_hot.append(time.perf_counter() - t)
    for k in range(300 if quick else 1500):
        b = bonds[k % len(bonds)]
        t = time.perf_counter()
        Book.from_compiled([compile_bond(b, settle)]).risk_one(0, 0.07)
        lat_cold.append(time.perf_counter() - t)
    res["single_bond_latency_hot"] = _pct(lat_hot)
    res["single_bond_latency_cold"] = _pct(lat_cold)

    # Certification cost
    t = time.perf_counter()
    m = 100 if quick else 400
    worst = 0.0
    for c, bk in zip(comp[:m], singles):
        p = float(bk.dirty_price(np.array([0.07]))[0])
        worst = max(worst, certify_price(c, 0.07, p).rel_error_bound)
    dt = time.perf_counter() - t
    res["certify"] = {"bonds": m, "ms_per_bond": round(dt / m * 1e3, 3), "worst_rel_error_bound": worst}

    # Adjoint vs bump-and-revalue for par-quote sensitivities
    tenors = [0.5, 1, 2, 3, 5, 7, 10, 15, 20, 30]
    par = [0.062, 0.0635, 0.065, 0.0662, 0.068, 0.069, 0.0705, 0.0712, 0.0718, 0.072]
    curve = bootstrap(tenors, par)
    cb = CurveBook.from_compiled(comp)
    t = time.perf_counter()
    adj = cb.quote_deltas(curve, par)
    t_adj = time.perf_counter() - t
    t = time.perf_counter()
    h = 1e-6
    fd = np.zeros_like(adj)
    for k in range(len(par)):
        up, dn = list(par), list(par)
        up[k] += h
        dn[k] -= h
        fd[:, k] = (cb.dirty(bootstrap(tenors, up)) - cb.dirty(bootstrap(tenors, dn))) / (2 * h)
    t_fd = time.perf_counter() - t
    res["quote_sensitivities"] = {
        "bonds": len(comp), "quotes": len(par),
        "adjoint_ms": round(t_adj * 1e3, 2), "bump_central_ms": round(t_fd * 1e3, 2),
        "speedup": round(t_fd / t_adj, 1),
        "max_abs_diff_vs_bump": float(np.max(np.abs(adj - fd))),
    }
    big = str(sizes[-1])
    res["headline"] = {
        f"batch price {big} bonds": f"{res['batch_price'][big]['ms']} ms ({res['batch_price'][big]['bonds_per_sec']:,}/s)",
        f"batch yield solve {big} bonds": f"{res['batch_yield_solve'][big]['ms']} ms, "
                                          f"{res['batch_yield_solve'][big]['mean_newton_iters']} Newton iters avg",
        "single bond risk latency (hot)": f"p50 {res['single_bond_latency_hot']['p50_us']} us, p99 {res['single_bond_latency_hot']['p99_us']} us",
        "certification": f"{res['certify']['ms_per_bond']} ms/bond, worst proven rel error {res['certify']['worst_rel_error_bound']:.1e}",
        "par-quote deltas": f"adjoint {res['quote_sensitivities']['speedup']}x faster than bumping, "
                            f"max diff {res['quote_sensitivities']['max_abs_diff_vs_bump']:.1e}",
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res
