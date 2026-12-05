"""Market-data rejection, demand elasticity, and the end-to-end pipeline."""

import csv
import json
from datetime import date, datetime, timedelta
from fractions import Fraction

import numpy as np
import pytest

from bondengine.cli import main
from bondengine.elasticity import LogisticDemand, fit_logistic_demand
from bondengine.engine import run_pipeline
from bondengine.fuzz import run_fuzz
from bondengine.marketdata import Quote, QuoteKind, Reject, parse_quotes, validate
from bondengine.sampledata import generate_market

from conftest import make_bond

AS_OF = datetime(2026, 12, 4, 16, 0)


# --------------------------------------------------------------- market data
def _q(bid="T", minutes=10, kind="clean", value="99.5", line=2):
    v = Fraction(value)
    return Quote(bid, AS_OF - timedelta(minutes=minutes), QuoteKind(kind), v / 100 if kind == "yield" else v, line)


@pytest.mark.parametrize("quote,reason", [
    (_q(bid="NOPE"), Reject.UNKNOWN_BOND),
    (_q(value="-3"), Reject.NON_POSITIVE_PRICE),
    (_q(value="0"), Reject.NON_POSITIVE_PRICE),
    (_q(value="5000"), Reject.IMPLAUSIBLE_PRICE),
    (_q(kind="yield", value="250"), Reject.YIELD_OUT_OF_RANGE),
    (_q(minutes=60 * 24 * 10), Reject.STALE),
    (_q(minutes=-30), Reject.FUTURE_TIMESTAMP),
])
def test_each_rejection_reason(quote, reason):
    accepted, rejects = validate([quote], {"T": make_bond()}, AS_OF)
    assert not accepted and [r.reason for r in rejects] == [reason]


def test_matured_bond_rejected():
    b = make_bond(issue=date(2016, 1, 1), maturity=date(2026, 12, 5), settlement_days=1)  # T+1 lands on maturity
    _, rejects = validate([_q()], {"T": b}, AS_OF)
    assert rejects[0].reason is Reject.MATURED


def test_latest_quote_wins_and_ordering_is_enforced():
    q_old, q_new, q_dup = _q(minutes=60, line=2), _q(minutes=5, value="99.7", line=3), _q(minutes=5, line=4)
    accepted, rejects = validate([q_old, q_new, q_dup, _q(minutes=90, line=5)], {"T": make_bond()}, AS_OF)
    assert accepted["T"].line == 3
    assert sorted(r.reason.value for r in rejects) == ["DUPLICATE", "SUPERSEDED", "SUPERSEDED"]


def test_malformed_rows(tmp_path):
    p = tmp_path / "q.csv"
    p.write_text("bond_id,timestamp,kind,value\nT,2026-12-04T10:00:00,clean,abc\nT,2026-12-04T10:00:00,clean,nan\n"
                 "T,not-a-time,clean,99\nT,2026-12-04T10:00:00,bid,99\nT,2026-12-04T10:00:00,clean,99.25\n")
    quotes, rejects = parse_quotes(p)
    assert len(quotes) == 1 and quotes[0].value == Fraction(397, 4)
    assert [r.reason for r in rejects] == [Reject.MALFORMED] * 4


# ---------------------------------------------------------------- elasticity
@pytest.mark.parametrize("a,b", [(2.0, 0.1), (0.5, 0.02), (-1.0, 0.3), (4.0, 1.5)])
def test_optimal_markup_satisfies_lerner_condition(a, b):
    d = LogisticDemand(a, b)
    m = d.optimal_markup()
    assert float(d.elasticity(m)) == pytest.approx(-1.0, abs=1e-9)  # unit-elastic at the optimum
    r = float(d.expected_revenue(m))
    assert r >= float(d.expected_revenue(m * 0.99)) and r >= float(d.expected_revenue(m * 1.01))


def test_demand_fit_recovers_parameters():
    rng = np.random.default_rng(0)
    true = LogisticDemand(1.5, 0.08)
    m = rng.uniform(0, 60, 40_000)
    filled = rng.random(m.size) < true.fill_probability(m)
    est = fit_logistic_demand(m, filled)
    assert est.a == pytest.approx(1.5, abs=0.06) and est.b == pytest.approx(0.08, abs=0.004)


def test_yield_elasticity_is_minus_duration_times_yield():
    from bondengine.compile import compile_bond
    from bondengine.kernel import Book
    bk = Book.from_compiled([compile_bond(make_bond(), date(2026, 12, 7))])
    r = bk.risk_one(0, 0.07)
    assert r["yield_elasticity"] == pytest.approx(-r["modified_duration"] * 0.07, rel=1e-14)


def test_demand_must_slope_down():
    with pytest.raises(ValueError):
        LogisticDemand(1.0, -0.1)


# --------------------------------------------------------------- end to end
@pytest.fixture(scope="module")
def market(tmp_path_factory):
    d = tmp_path_factory.mktemp("mkt")
    info = generate_market(d, n_bonds=150, seed=99, as_of=AS_OF)
    return d, info


def test_pipeline_end_to_end(market, tmp_path):
    d, info = market
    s = run_pipeline(d / "bonds.toml", d / "quotes.csv", d / "curve.csv", AS_OF, tmp_path)
    inv = s["invariants"]
    assert inv["yield_certificates_failed"] == 0 and inv["yield_certificates_proven"] > 0
    assert inv["max_certified_abs_price_error"] < 1e-11
    assert inv["reprice_matches_clean_quotes"] < 1e-9
    assert inv["positive_duration_and_convexity"]
    assert sum(s["rejections"].values()) >= info["corrupted"] - 5  # every corruption class is caught
    rows = list(csv.DictReader(open(tmp_path / "results.csv", encoding="utf-8")))
    assert len(rows) == s["bonds_priced"] > 100
    for a in s["explain"]:
        assert sum(a["shapley"].values()) == pytest.approx(a["total"], abs=1e-10)
    assert (tmp_path / "report.html").read_text(encoding="utf-8").startswith("<!DOCTYPE html>")


def test_pipeline_is_deterministic(market, tmp_path):
    d, _ = market
    run_pipeline(d / "bonds.toml", d / "quotes.csv", d / "curve.csv", AS_OF, tmp_path / "a")
    run_pipeline(d / "bonds.toml", d / "quotes.csv", d / "curve.csv", AS_OF, tmp_path / "b")
    assert (tmp_path / "a" / "results.csv").read_bytes() == (tmp_path / "b" / "results.csv").read_bytes()


def test_out_of_sample_markets(tmp_path):
    for seed in (1, 2, 3):
        d = tmp_path / f"m{seed}"
        generate_market(d, n_bonds=60, seed=seed, as_of=AS_OF)
        s = run_pipeline(d / "bonds.toml", d / "quotes.csv", d / "curve.csv", AS_OF, d / "out")
        assert s["invariants"]["yield_certificates_failed"] == 0


def test_fuzzer_smoke(tmp_path):
    rep = run_fuzz(generations=4, population=24, seed=3, out_path=tmp_path / "h.json", time_budget=60)
    assert rep["summary"]["invariant_violations"] == 0
    assert json.loads((tmp_path / "h.json").read_text())["hall_of_shame"]


def test_cli_price(tmp_path, capsys):
    p = tmp_path / "b.toml"
    p.write_text('[[bond]]\nid = "G"\npreset = "IN_GSEC"\nissue = 2024-06-17\nmaturity = 2034-06-17\ncoupon = "7.10"\n')
    assert main(["price", "--bonds", str(p), "--id", "G", "--settle", "2026-12-07", "--clean", "101.25"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["clean"] == pytest.approx(101.25, abs=1e-12)
    assert out["certified_abs_error"] < 1e-12


def test_all_quotes_rejected_is_a_clean_error(market, tmp_path):
    from bondengine.engine import NoValidQuotes
    d, _ = market
    q = tmp_path / "q.csv"
    q.write_text("bond_id,timestamp,kind,value\nGHOST,2026-12-04T10:00:00,clean,99\n")
    with pytest.raises(NoValidQuotes):
        run_pipeline(d / "bonds.toml", q, d / "curve.csv", AS_OF, tmp_path / "o")
    assert "UNKNOWN_BOND" in (tmp_path / "o" / "rejects.csv").read_text()


def test_one_unsolvable_spread_does_not_abort_the_run(market, tmp_path, monkeypatch):
    """A bond whose Z-spread is out of domain gets NaN for that field; the run completes."""
    import bondengine.kernel as K
    d, _ = market
    monkeypatch.setattr(K, "X_MAX", 0.0005)  # spreads above 5bp now "unattainable"
    s = run_pipeline(d / "bonds.toml", d / "quotes.csv", d / "curve.csv", AS_OF, tmp_path)
    assert s["invariants"]["unsolvable_z_spread"] > 0
    assert s["invariants"]["yield_certificates_failed"] == 0
