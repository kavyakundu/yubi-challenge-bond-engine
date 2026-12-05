"""Pricing receipts: reproduction, tamper evidence, cross-machine tolerance."""

import json
from datetime import datetime

import pytest

from bondengine.engine import run_pipeline
from bondengine.receipts import GENESIS, _canon_json, _digest, bond_from_canonical, bond_to_canonical, verify_receipts
from bondengine.sampledata import generate_market

from conftest import make_bond

AS_OF = datetime(2026, 12, 4, 16, 0)


@pytest.fixture(scope="module")
def receipts(tmp_path_factory):
    d = tmp_path_factory.mktemp("rc")
    generate_market(d, n_bonds=40, seed=5, as_of=AS_OF)
    run_pipeline(d / "bonds.toml", d / "quotes.csv", d / "curve.csv", AS_OF, d / "out")
    return (d / "out" / "receipts.jsonl").read_text(encoding="utf-8").splitlines()


def _write(tmp_path, lines):
    p = tmp_path / "r.jsonl"
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def _rechain(records):
    """Re-sign a list of receipt bodies (what a forger with write access could do)."""
    out, prev = [], GENESIS
    for i, r in enumerate(records):
        r = {k: v for k, v in r.items() if k != "hash"}
        r["seq"], r["prev"] = i, prev
        h = _digest(r)
        out.append(_canon_json({**r, "hash": h}))
        prev = h
    return out


def test_round_trip_canonical_term_sheet():
    b = make_bond(calendar="IN", bdc="modified_following", amortization=[{"date": __import__("datetime").date(2025, 1, 15), "percent": "10"}])
    assert bond_from_canonical(json.loads(json.dumps(bond_to_canonical(b)))) == b


def test_clean_log_replays_bit_identically(receipts, tmp_path):
    rep = verify_receipts(_write(tmp_path, receipts))
    assert rep.ok and rep.bit_identical == rep.total == len(receipts)


def test_edited_receipt_detected(receipts, tmp_path):
    lines = list(receipts)
    lines[3] = lines[3].replace('"kind":"clean"', '"kind":"yield"', 1) if '"kind":"clean"' in lines[3] else lines[3].replace('"kind":"yield"', '"kind":"clean"', 1)
    rep = verify_receipts(_write(tmp_path, lines))
    assert any("hash mismatch" in f["error"] for f in rep.failures)


def test_deleted_or_reordered_receipt_detected(receipts, tmp_path):
    assert any("chain broken" in f["error"] for f in verify_receipts(_write(tmp_path, receipts[:2] + receipts[3:])).failures)
    swapped = [receipts[1], receipts[0]] + receipts[2:]
    assert any("chain broken" in f["error"] for f in verify_receipts(_write(tmp_path, swapped)).failures)


def test_resigned_forgery_caught_by_recomputation(receipts, tmp_path):
    recs = [json.loads(x) for x in receipts]
    out = recs[5]["outputs"]
    out["dirty"] = out["dirty"] + 0.01
    out["dirty_hex"] = out["dirty"].hex()
    rep = verify_receipts(_write(tmp_path, _rechain(recs)))
    assert [f["error"] for f in rep.failures] == ["published price outside its proven bound"]


def test_last_bit_difference_passes_via_certificate(receipts, tmp_path):
    """Simulate another CPU/libm differing in the last bit: accepted by the proof, not by bit equality."""
    recs = [json.loads(x) for x in receipts]
    k = next(i for i, r in enumerate(recs) if r["inputs"]["quote"]["kind"] == "yield")
    out = recs[k]["outputs"]
    import math
    out["dirty"] = math.nextafter(out["dirty"], math.inf)
    out["dirty_hex"] = out["dirty"].hex()
    out["certified_abs_error"] = out["certified_abs_error"] * 4  # a looser but still proven bound
    rep = verify_receipts(_write(tmp_path, _rechain(recs)))
    assert rep.ok and rep.within_certified_bound == 1
