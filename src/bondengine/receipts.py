"""Pricing receipts: every published number can be re-derived and audited.

Each priced bond gets a receipt holding *everything* needed to reproduce it:
the canonical term sheet (including the full calendar definition), the
settlement date, the exact quote, the engine version, and the outputs as
exact float hex. Receipts form a hash chain (each embeds the previous
receipt's SHA-256), so any edit, deletion or reordering of the log is
detected.

``verify`` replays every receipt:

1. **Integrity**: recompute each hash and check the chain links.
2. **Reproduction**: recompute the price/yield from the embedded inputs.
   Bit-identical output passes outright.
3. **Cross-machine fallback**: a different CPU/libm may differ in the last
   bit of ``exp``. Then we fall back to the interval-arithmetic certificate,
   which is pure-integer/mpmath and therefore machine-independent: the
   receipt passes if its published price lies within its published proven
   error bound of the *exact* price recomputed here.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, fields
from datetime import date
from fractions import Fraction
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from . import __version__
from .calendars import BDC, Calendar
from .certify import price_enclosure
from .compile import Measure, compile_bond
from .daycount import DayCount
from .instruments import Bond
from .kernel import Book
from .schedule import Stub

GENESIS = "0" * 64


# ------------------------------------------------------------ canonical form
def _enc(v: Any) -> Any:
    if isinstance(v, Fraction):
        return f"{v.numerator}/{v.denominator}"
    if isinstance(v, date):
        return v.isoformat()
    if isinstance(v, (DayCount, BDC, Stub)):
        return v.value
    if isinstance(v, Calendar):
        return {"name": v.name, "weekend": sorted(v.weekend),
                "fixed_holidays": sorted([list(x) for x in v.fixed_holidays]),
                "holidays": sorted(d.isoformat() for d in v.holidays)}
    if isinstance(v, tuple):
        return [_enc(x) for x in v]
    return v


def bond_to_canonical(b: Bond) -> dict:
    return {f.name: _enc(getattr(b, f.name)) for f in fields(b)}


def bond_from_canonical(d: dict) -> Bond:
    cal = d["calendar"]
    return Bond(
        id=d["id"],
        issue=date.fromisoformat(d["issue"]),
        maturity=date.fromisoformat(d["maturity"]),
        coupon=Fraction(d["coupon"]),
        frequency=int(d["frequency"]),
        daycount=DayCount(d["daycount"]),
        face=Fraction(d["face"]),
        redemption=Fraction(d["redemption"]),
        calendar=Calendar(cal["name"], frozenset(cal["weekend"]),
                          frozenset(tuple(x) for x in cal["fixed_holidays"]),
                          frozenset(date.fromisoformat(x) for x in cal["holidays"])),
        bdc=BDC(d["bdc"]),
        eom=bool(d["eom"]),
        stub=Stub(d["stub"]),
        first_coupon=date.fromisoformat(d["first_coupon"]) if d["first_coupon"] else None,
        settlement_days=int(d["settlement_days"]),
        ex_coupon_days=int(d["ex_coupon_days"]),
        amortization=tuple((date.fromisoformat(a), Fraction(f)) for a, f in d["amortization"]),
    )


def _canon_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _digest(body: dict) -> str:
    return hashlib.sha256(_canon_json(body).encode("ascii")).hexdigest()


# ------------------------------------------------------------------ writing
@dataclass(frozen=True)
class PricedRecord:
    bond: Bond
    settle: date
    measure: Measure
    quote_kind: str  # "clean" | "yield"
    quote_value: Fraction  # clean per 100, or yield as decimal
    yield_: float
    dirty: float
    cert_abs_error: float


def write_receipts(path: Path, records: Iterable[PricedRecord], as_of: str) -> str:
    """Write a hash-chained JSONL log; returns the head hash."""
    prev = GENESIS
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        for seq, r in enumerate(records):
            body = {
                "seq": seq,
                "prev": prev,
                "engine": __version__,
                "as_of": as_of,
                "inputs": {
                    "term_sheet": bond_to_canonical(r.bond),
                    "settle": r.settle.isoformat(),
                    "measure": r.measure.value,
                    "quote": {"kind": r.quote_kind, "value": _enc(r.quote_value)},
                },
                "outputs": {
                    "yield_hex": float(r.yield_).hex(),
                    "dirty_hex": float(r.dirty).hex(),
                    "yield": r.yield_,
                    "dirty": r.dirty,
                    "certified_abs_error": r.cert_abs_error,
                },
            }
            h = _digest(body)
            fh.write(_canon_json({**body, "hash": h}) + "\n")
            prev = h
    return prev


# ---------------------------------------------------------------- verifying
@dataclass
class VerifyReport:
    total: int = 0
    bit_identical: int = 0
    within_certified_bound: int = 0
    failures: list = None
    head: str = GENESIS

    @property
    def ok(self) -> bool:
        return not self.failures and self.total > 0

    def as_dict(self) -> dict:
        return {"receipts": self.total, "bit_identical": self.bit_identical,
                "within_certified_bound": self.within_certified_bound,
                "failures": self.failures[:20], "n_failures": len(self.failures),
                "head_hash": self.head, "ok": self.ok}


def _recompute(body: dict) -> tuple[float, float, object]:
    inp = body["inputs"]
    bond = bond_from_canonical(inp["term_sheet"])
    c = compile_bond(bond, date.fromisoformat(inp["settle"]), Measure(inp["measure"]))
    bk = Book.from_compiled([c])
    q = Fraction(inp["quote"]["value"])
    if inp["quote"]["kind"] == "clean":
        y = float(bk.solve_yield_from_dirty(np.array([float(q + c.accrued)]))[0])
    else:
        y = float(q)
    dirty = bk.risk_one(0, y)["dirty"]
    return y, dirty, c


def verify_receipts(path: Path) -> VerifyReport:
    rep = VerifyReport(failures=[])
    prev = GENESIS
    with open(path, encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            rep.total += 1
            try:
                rec = json.loads(line)
                h = rec.pop("hash")
            except (json.JSONDecodeError, KeyError):
                rep.failures.append({"line": line_no, "error": "unparseable receipt"})
                continue
            if _digest(rec) != h:
                rep.failures.append({"line": line_no, "error": "hash mismatch (receipt edited)"})
                prev = h
                continue
            if rec.get("prev") != prev or rec.get("seq") != line_no - 1:
                rep.failures.append({"line": line_no, "error": "chain broken (receipt removed or reordered)"})
            prev = h
            try:
                y, dirty, c = _recompute(rec)
            except Exception as e:  # inputs no longer price: report, never crash
                rep.failures.append({"line": line_no, "error": f"recompute failed: {e}"})
                continue
            out = rec["outputs"]
            if y.hex() == out["yield_hex"] and float(dirty).hex() == out["dirty_hex"]:
                rep.bit_identical += 1
                continue
            # Machine-independent fallback: exact enclosure at the published yield.
            enc = price_enclosure(c, float.fromhex(out["yield_hex"]))
            from mpmath import mp, mpf
            bound = out["certified_abs_error"]
            with mp.workprec(128):
                pub = mpf(float.fromhex(out["dirty_hex"]))
                dist = max(abs(pub - mpf(enc.a)), abs(mpf(enc.b) - pub))
                within = bound is not None and dist <= mpf(bound)
            q = rec["inputs"]["quote"]
            if within and q["kind"] == "clean":  # published yield must still reproduce the quote
                target = float(Fraction(q["value"]) + c.accrued)
                within = abs(float.fromhex(out["dirty_hex"]) - target) <= 1e-12 * target
            if within:
                rep.within_certified_bound += 1
            else:
                rep.failures.append({"line": line_no, "error": "published price outside its proven bound",
                                     "bond": rec["inputs"]["term_sheet"]["id"]})
    rep.head = prev
    return rep
