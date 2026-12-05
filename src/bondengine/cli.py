"""Command-line entry point: ``python -m bondengine <command>``."""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import date, datetime
from fractions import Fraction
from pathlib import Path

DEFAULT_AS_OF = "2026-12-04T16:00:00"


def _p(*a) -> None:
    print(*a, flush=True)


def cmd_generate(args) -> int:
    from .sampledata import generate_market
    info = generate_market(args.out, n_bonds=args.bonds, seed=args.seed, as_of=datetime.fromisoformat(args.as_of))
    _p(json.dumps(info, indent=2))
    return 0


def _load_calendars(args) -> None:
    from .calendars import load_calendar
    for f in getattr(args, "calendar_file", None) or []:
        load_calendar(f)


def cmd_run(args) -> int:
    from .engine import run_pipeline
    _load_calendars(args)
    data = Path(args.data)
    s = run_pipeline(data / "bonds.toml", data / "quotes.csv", data / "curve.csv",
                     datetime.fromisoformat(args.as_of), Path(args.out),
                     certify_n=args.certify)
    _print_summary(s, Path(args.out))
    return 0 if s["invariants"]["yield_certificates_failed"] == 0 else 1


def _print_summary(s: dict, out: Path) -> None:
    inv = s["invariants"]
    _p("")
    _p(f"  priced            {s['bonds_priced']:>8,} bonds   (universe {s['bonds_in_universe']:,})")
    _p(f"  rejected quotes   {sum(s['rejections'].values()):>8,}         {s['rejections']}")
    _p(f"  newton iterations mean {s['newton_iterations']['mean']:.2f}, max {s['newton_iterations']['max']}")
    _p(f"  max |fast - exact| price error, PROVEN   {inv['max_certified_abs_price_error']:.2e}")
    _p(f"  max yield bracket width, PROVEN          {inv['max_certified_yield_bracket']:.2e}")
    _p(f"  yield certificates: {inv['yield_certificates_proven']} proven, {inv['yield_certificates_failed']} failed")
    _p(f"  re-priced clean quotes max abs diff      {inv['reprice_matches_clean_quotes']:.2e}")
    _p("  stage timings (ms): " + ", ".join(f"{k}={v:.1f}" for k, v in s["timings_ms"].items()))
    _p(f"  outputs: {out / 'results.csv'}, {out / 'rejects.csv'}, {out / 'summary.json'}, {out / 'report.html'}")


def cmd_fuzz(args) -> int:
    from .fuzz import run_fuzz
    rep = run_fuzz(generations=args.generations, population=args.population, seed=args.seed,
                   out_path=Path(args.out) / "hall_of_shame.json", time_budget=args.time_budget)
    _p(json.dumps(rep["summary"], indent=2))
    return 0 if rep["summary"]["invariant_violations"] == 0 else 1


def cmd_bench(args) -> int:
    from .bench import run_bench
    res = run_bench(quick=args.quick, out_path=Path(args.out) / "bench.json")
    _p(json.dumps(res, indent=2))
    return 0


def cmd_price(args) -> int:
    from .certify import certify_price
    from .compile import Measure, compile_bond
    from .instruments import load_bonds
    from .kernel import Book
    import numpy as np
    _load_calendars(args)
    bonds = {b.id: b for b in load_bonds(args.bonds)}
    b = bonds[args.id]
    settle = date.fromisoformat(args.settle) if args.settle else b.settlement_date(date.today())
    c = compile_bond(b, settle, Measure(args.measure))
    bk = Book.from_compiled([c])
    if args.yield_pct is not None:
        y = args.yield_pct / 100
    else:
        y = float(bk.solve_yield_from_clean(np.array([float(Fraction(args.clean))]))[0])
    r = {k: float(v[0]) for k, v in bk.risk(np.array([y])).items()}
    cert = certify_price(c, y, r["dirty"])
    out = {"bond": b.id, "settle": settle.isoformat(), "measure": args.measure, "yield_pct": 100 * y,
           **r, "accrued": float(c.accrued), "certified_abs_error": cert.abs_error_bound,
           "cash_flows": [{"pay": d.isoformat(), "amount": float(a), "exponent": float(e)}
                          for d, a, e in zip(c.pay_dates, c.amounts, c.exponents)]}
    _p(json.dumps(out, indent=2))
    return 0


def cmd_verify(args) -> int:
    from .receipts import verify_receipts
    rep = verify_receipts(Path(args.receipts)).as_dict()
    _p(json.dumps(rep, indent=2))
    return 0 if rep["ok"] else 1


def cmd_demo(args) -> int:
    t0 = time.perf_counter()
    data = Path(args.data)
    out = Path(args.out)
    if not (data / "bonds.toml").exists():
        _p(f"[1/4] generating synthetic market in {data} (seed {args.seed})")
        from .sampledata import generate_market
        generate_market(data, n_bonds=args.bonds, seed=args.seed, as_of=datetime.fromisoformat(DEFAULT_AS_OF))
    else:
        _p(f"[1/4] using market data in {data}")
    _p("[2/4] pricing pipeline: validate -> compile -> batch solve -> certify -> explain")
    from .engine import run_pipeline
    s = run_pipeline(data / "bonds.toml", data / "quotes.csv", data / "curve.csv",
                     datetime.fromisoformat(DEFAULT_AS_OF), out, certify_n=None)
    _print_summary(s, out)
    from .receipts import verify_receipts
    vr = verify_receipts(out / "receipts.jsonl")
    _p(f"  receipts: {vr.total} written, replayed {vr.bit_identical} bit-identical, "
       f"{vr.within_certified_bound} within proven bound, {len(vr.failures)} failed; head {vr.head[:16]}...")
    _p("[3/4] adversarial fuzzer (bounded budget)")
    from .fuzz import run_fuzz
    rep = run_fuzz(generations=12, population=48, seed=args.seed, out_path=out / "hall_of_shame.json", time_budget=40)
    _p("  " + json.dumps(rep["summary"]))
    _p("[4/4] benchmarks (quick)")
    from .bench import run_bench
    b = run_bench(quick=True, out_path=out / "bench.json")
    for k, v in b["headline"].items():
        _p(f"  {k}: {v}")
    ok = (s["invariants"]["yield_certificates_failed"] == 0 and rep["summary"]["invariant_violations"] == 0
          and vr.ok)
    _p(f"\nDONE in {time.perf_counter() - t0:.1f}s - {'ALL INVARIANTS HOLD' if ok else 'INVARIANT VIOLATION'}; open {out / 'report.html'}")
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="bondengine", description="Verifiable, explainable bond pricing engine")
    sub = ap.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", help="write a seeded synthetic market")
    g.add_argument("--out", default="data/sample")
    g.add_argument("--bonds", type=int, default=2000)
    g.add_argument("--seed", type=int, default=7)
    g.add_argument("--as-of", default=DEFAULT_AS_OF)
    g.set_defaults(fn=cmd_generate)

    r = sub.add_parser("run", help="price a market directory (bonds.toml, quotes.csv, curve.csv)")
    r.add_argument("--data", default="data/sample")
    r.add_argument("--out", default="out")
    r.add_argument("--as-of", default=DEFAULT_AS_OF)
    r.add_argument("--certify", type=int, default=None, help="certify a sample of N bonds (default: all)")
    r.add_argument("--calendar-file", action="append", help="holiday calendar TOML (repeatable)")
    r.set_defaults(fn=cmd_run)

    d = sub.add_parser("demo", help="end-to-end: data, pipeline, fuzzer, benchmarks")
    d.add_argument("--data", default="data/sample")
    d.add_argument("--out", default="out")
    d.add_argument("--bonds", type=int, default=2000)
    d.add_argument("--seed", type=int, default=7)
    d.set_defaults(fn=cmd_demo)

    f = sub.add_parser("fuzz", help="evolutionary search for term sheets that break invariants")
    f.add_argument("--generations", type=int, default=40)
    f.add_argument("--population", type=int, default=64)
    f.add_argument("--seed", type=int, default=1)
    f.add_argument("--time-budget", type=float, default=600)
    f.add_argument("--out", default="out")
    f.set_defaults(fn=cmd_fuzz)

    v = sub.add_parser("verify", help="replay and audit a receipts.jsonl log")
    v.add_argument("receipts", nargs="?", default="out/receipts.jsonl")
    v.set_defaults(fn=cmd_verify)

    b = sub.add_parser("bench", help="throughput / latency benchmarks")
    b.add_argument("--quick", action="store_true")
    b.add_argument("--out", default="out")
    b.set_defaults(fn=cmd_bench)

    p = sub.add_parser("price", help="price one bond from a term-sheet file")
    p.add_argument("--bonds", required=True)
    p.add_argument("--id", required=True)
    p.add_argument("--settle")
    p.add_argument("--measure", default="street", choices=["street", "xirr"])
    p.add_argument("--calendar-file", action="append", help="holiday calendar TOML (repeatable)")
    q = p.add_mutually_exclusive_group(required=True)
    q.add_argument("--yield-pct", type=float)
    q.add_argument("--clean")
    p.set_defaults(fn=cmd_price)

    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
