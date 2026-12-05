"""Seeded synthetic market generator (term sheets, par curve, quotes).

The generator is deliberately hostile: irregular issue dates (stubs),
month-end and Feb-29 maturities, amortisers, ex-coupon windows, zero-coupon
bills, and ~5% corrupted quotes of every rejection class. Change ``--seed``
to get an out-of-sample market with the same statistical shape.
"""

from __future__ import annotations

import csv
import random
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np

from .compile import compile_bond
from .curve import CurveBook, bootstrap
from .dates import add_months
from .instruments import bond_from_dict

TENORS = [0.5, 1, 2, 3, 5, 7, 10, 15, 20, 30]


def _par_curve(rng: random.Random) -> list[float]:
    level = rng.uniform(5.6, 7.0)
    slope = rng.uniform(-0.2, 1.2)
    hump = rng.uniform(-0.3, 0.3)
    out = []
    for t in TENORS:
        x = 1 - np.exp(-t / 4)
        out.append(round(level + slope * x + hump * x * np.exp(-t / 10), 4))
    return out


def _toml_value(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, date):
        return v.isoformat()
    if isinstance(v, list):
        return "[" + ", ".join("{ " + ", ".join(f"{k} = {_toml_value(x)}" for k, x in d.items()) + " }" for d in v) + "]"
    return '"' + str(v).replace('"', '\\"') + '"'


def _bond_spec(rng: random.Random, i: int, settle: date) -> dict:
    kind = rng.choices(["GSEC", "SDL", "CORP", "TBILL", "UST", "EURO", "CORPQ"],
                       weights=[30, 15, 30, 5, 7, 5, 8])[0]
    coupon = f"{rng.uniform(5.5, 9.5):.2f}"
    if kind in ("GSEC", "SDL"):
        issue = date(rng.randint(2006, 2026), rng.randint(1, 12), rng.randint(1, 28))
        years = rng.choice([5, 7, 10, 14, 15, 20, 30, 40]) if kind == "GSEC" else 10
        mat = add_months(issue, 12 * years)
        d = {"id": f"{kind}{i:05d}", "preset": "IN_" + kind, "issue": issue, "maturity": mat, "coupon": coupon}
    elif kind == "CORP":
        issue = date(rng.randint(2016, 2026), rng.randint(1, 12), rng.randint(1, 28))
        mat = issue + timedelta(days=rng.randint(400, 15 * 365))
        d = {"id": f"CORP{i:05d}", "preset": "IN_CORP", "issue": issue, "maturity": mat, "coupon": coupon}
        if rng.random() < 0.15:
            d["stub"] = "long_first"
        if rng.random() < 0.15 and "stub" not in d:
            from .schedule import generate
            ends = [p.end for p in generate(issue, mat, 1)][:-1]
            future = [e for e in ends if e > settle]
            if len(future) >= 2:
                picks = sorted(rng.sample(future, k=min(len(future) - 1, rng.randint(1, 3))))
                d["amortization"] = [{"date": e, "percent": "20"} for e in picks]
    elif kind == "CORPQ":
        issue = date(rng.randint(2020, 2026), rng.randint(1, 12), rng.randint(1, 28))
        mat = issue + timedelta(days=rng.randint(500, 8 * 365))
        d = {"id": f"CORPQ{i:05d}", "preset": "IN_CORP", "issue": issue, "maturity": mat, "coupon": coupon,
             "frequency": rng.choice([4, 12]), "daycount": "ACT/365F", "stub": rng.choice(["short_first", "long_first"])}
    elif kind == "TBILL":
        issue = settle - timedelta(days=rng.randint(1, 80))
        mat = issue + timedelta(days=rng.choice([91, 182, 364]))
        d = {"id": f"TBILL{i:05d}", "preset": "IN_TBILL", "issue": issue, "maturity": mat}
    elif kind == "UST":
        y = rng.randint(2016, 2026)
        mat_y = y + rng.choice([2, 5, 10, 30])
        mat = rng.choice([date(mat_y, 2, 28) if mat_y % 4 else date(mat_y, 2, 29), date(mat_y, 8, 31),
                          date(mat_y, 5, 15), date(mat_y, 11, 30)])
        issue = add_months(mat, -12 * (mat_y - y), eom=True) - timedelta(days=rng.randint(0, 20))
        d = {"id": f"UST{i:05d}", "preset": "US_TREASURY", "issue": issue, "maturity": mat, "coupon": coupon, "eom": True}
    else:
        issue = date(rng.randint(2016, 2026), rng.randint(1, 12), rng.randint(1, 28))
        mat = issue + timedelta(days=rng.randint(700, 12 * 365))
        d = {"id": f"EURO{i:05d}", "preset": "EUROBOND", "issue": issue, "maturity": mat, "coupon": coupon}
    return d


def generate_market(out_dir: str | Path, n_bonds: int = 2000, seed: int = 7,
                    as_of: datetime = datetime(2026, 12, 4, 16, 0)) -> dict:
    rng = random.Random(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    trade = as_of.date()

    specs, bonds = [], []
    while len(bonds) < n_bonds:
        spec = _bond_spec(rng, len(specs), trade)
        specs.append(spec)
        b = bond_from_dict(spec)
        if b.settlement_date(trade) < b.maturity and b.issue <= b.settlement_date(trade):
            bonds.append((spec, b))

    with open(out / "bonds.toml", "w", encoding="utf-8") as fh:
        fh.write(f"# synthetic market, seed={seed}, as_of={as_of.isoformat()}\n")
        for spec, _ in bonds:
            fh.write("\n[[bond]]\n")
            for k, v in spec.items():
                fh.write(f"{k} = {_toml_value(v)}\n")

    par = _par_curve(rng)
    with open(out / "curve.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["tenor_years", "par_yield_pct"])
        for t, y in zip(TENORS, par):
            w.writerow([t, y])
    curve = bootstrap(TENORS, [y / 100 for y in par])

    compiled = [compile_bond(b, b.settlement_date(trade)) for _, b in bonds]
    spreads = np.array([0.0 if b.id.startswith(("GSEC", "UST", "TBILL")) else
                        rng.uniform(0.002, 0.006) if b.id.startswith("SDL") else rng.uniform(0.006, 0.035)
                        for _, b in bonds])
    dirty = CurveBook.from_compiled(compiled).dirty(curve, spreads)
    clean = dirty - np.array([float(c.accrued) for c in compiled])

    rows = []
    ids = [b.id for _, b in bonds]
    for (spec, b), cp in zip(bonds, clean):
        ts = as_of - timedelta(minutes=rng.randint(1, 600))
        noisy = cp + rng.gauss(0, 0.02)
        if rng.random() < 0.15:  # a minority of venues quote yield; derived later
            rows.append([b.id, ts.isoformat(), "yield", "__Y__", cp])
        else:
            rows.append([b.id, ts.isoformat(), "clean", f"{noisy:.4f}", None])
    # Resolve yield quotes via the engine's own forward map would be circular;
    # approximate with a curve-consistent guess, rounded to 4 dp of percent.
    from .kernel import Book
    for r in rows:
        if r[3] == "__Y__":
            idx = ids.index(r[0])
            bk = Book.from_compiled([compiled[idx]])
            y = bk.solve_yield_from_clean(np.array([r[4]]))[0]
            r[3] = f"{100 * y:.4f}"
    rows = [r[:4] for r in rows]

    bad = []
    n_bad = max(10, n_bonds // 20)
    for _ in range(n_bad):
        victim = rng.choice(ids)
        kind = rng.randrange(8)
        ts = as_of - timedelta(minutes=rng.randint(1, 600))
        if kind == 0:
            bad.append([victim, ts.isoformat(), "clean", rng.choice(["abc", "nan", "", "inf", "1/0"])])
        elif kind == 1:
            bad.append([f"GHOST{rng.randint(0, 999):03d}", ts.isoformat(), "clean", "99.5"])
        elif kind == 2:
            bad.append([victim, ts.isoformat(), "clean", f"{-rng.uniform(1, 50):.4f}"])
        elif kind == 3:
            bad.append([victim, (as_of - timedelta(days=rng.randint(5, 60))).isoformat(), "clean", "100.0"])
        elif kind == 4:
            bad.append([victim, (as_of + timedelta(hours=rng.randint(1, 48))).isoformat(), "clean", "100.0"])
        elif kind == 5:
            bad.append([victim, ts.isoformat(), "yield", f"{rng.uniform(150, 900):.2f}"])
        elif kind == 6:
            bad.append([victim, ts.isoformat(), "clean", f"{rng.uniform(2000, 1e6):.2f}"])
        else:
            bad.append([victim, ts.isoformat(), "bid", "100"])
    rows += bad
    rng.shuffle(rows)
    with open(out / "quotes.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["bond_id", "timestamp", "kind", "value"])
        w.writerows(rows)
    return {"bonds": len(bonds), "quotes": len(rows), "corrupted": len(bad), "seed": seed, "as_of": as_of.isoformat()}
