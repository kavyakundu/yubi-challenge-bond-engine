"""Market-data ingestion with explicit, typed rejection.

Quotes are parsed as exact decimals (strings -> Fraction); a malformed,
stale, impossible or out-of-order quote is rejected with a reason code and
never reaches the pricer. "Garbage in, silent garbage out" is the failure
mode this layer exists to rule out.

CSV schema: ``bond_id,timestamp,kind,value`` with kind in {clean, yield};
yields are in percent (7.12 = 7.12%).
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import Enum
from fractions import Fraction
from pathlib import Path
from typing import Iterable, Mapping

from .instruments import Bond


class QuoteKind(str, Enum):
    CLEAN = "clean"
    YIELD = "yield"


class Reject(str, Enum):
    MALFORMED = "MALFORMED"
    UNKNOWN_BOND = "UNKNOWN_BOND"
    NON_POSITIVE_PRICE = "NON_POSITIVE_PRICE"
    IMPLAUSIBLE_PRICE = "IMPLAUSIBLE_PRICE"
    YIELD_OUT_OF_RANGE = "YIELD_OUT_OF_RANGE"
    STALE = "STALE"
    FUTURE_TIMESTAMP = "FUTURE_TIMESTAMP"
    MATURED = "MATURED"
    SUPERSEDED = "SUPERSEDED"
    DUPLICATE = "DUPLICATE"


@dataclass(frozen=True)
class Quote:
    bond_id: str
    timestamp: datetime
    kind: QuoteKind
    value: Fraction  # clean price per 100, or yield as a decimal (0.0712)
    line: int = 0


@dataclass(frozen=True)
class Rejection:
    line: int
    bond_id: str
    reason: Reject
    detail: str


@dataclass(frozen=True)
class ValidationLimits:
    max_age: timedelta = timedelta(days=3)
    min_clean: Fraction = Fraction(1)  # per 100 face
    max_clean: Fraction = Fraction(1000)
    min_yield: Fraction = Fraction(-5, 100)
    max_yield: Fraction = Fraction(1)  # 100%


def parse_quotes(path: str | Path) -> tuple[list[Quote], list[Rejection]]:
    quotes, rejects = [], []
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        required = {"bond_id", "timestamp", "kind", "value"}
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError(f"quote file must have columns {sorted(required)}")
        for i, row in enumerate(reader, start=2):
            bid = (row.get("bond_id") or "").strip()
            try:
                ts = datetime.fromisoformat(row["timestamp"].strip())
                kind = QuoteKind(row["kind"].strip().lower())
                raw = row["value"].strip()
                val = Fraction(raw)  # rejects nan/inf/garbage
                if kind is QuoteKind.YIELD:
                    val /= 100
                quotes.append(Quote(bid, ts, kind, val, i))
            except (ValueError, KeyError, AttributeError, ZeroDivisionError) as e:
                rejects.append(Rejection(i, bid, Reject.MALFORMED, str(e)[:120]))
    return quotes, rejects


def validate(
    quotes: Iterable[Quote],
    bonds: Mapping[str, Bond],
    as_of: datetime,
    limits: ValidationLimits = ValidationLimits(),
) -> tuple[dict[str, Quote], list[Rejection]]:
    """Keep the latest valid quote per bond; reject everything else with a reason."""
    latest: dict[str, Quote] = {}
    rejects: list[Rejection] = []
    for q in quotes:
        bond = bonds.get(q.bond_id)
        if bond is None:
            rejects.append(Rejection(q.line, q.bond_id, Reject.UNKNOWN_BOND, "no term sheet"))
            continue
        if q.timestamp > as_of:
            rejects.append(Rejection(q.line, q.bond_id, Reject.FUTURE_TIMESTAMP, q.timestamp.isoformat()))
            continue
        if q.timestamp < as_of - limits.max_age:
            rejects.append(Rejection(q.line, q.bond_id, Reject.STALE, q.timestamp.isoformat()))
            continue
        if bond.settlement_date(as_of.date()) >= bond.maturity:
            rejects.append(Rejection(q.line, q.bond_id, Reject.MATURED, str(bond.maturity)))
            continue
        if q.kind is QuoteKind.CLEAN:
            if q.value <= 0:
                rejects.append(Rejection(q.line, q.bond_id, Reject.NON_POSITIVE_PRICE, str(float(q.value))))
                continue
            if not (limits.min_clean <= q.value <= limits.max_clean):
                rejects.append(Rejection(q.line, q.bond_id, Reject.IMPLAUSIBLE_PRICE, str(float(q.value))))
                continue
        elif not (limits.min_yield <= q.value <= limits.max_yield):
            rejects.append(Rejection(q.line, q.bond_id, Reject.YIELD_OUT_OF_RANGE, str(float(q.value))))
            continue
        prev = latest.get(q.bond_id)
        if prev is not None:
            if q.timestamp == prev.timestamp:
                rejects.append(Rejection(q.line, q.bond_id, Reject.DUPLICATE, q.timestamp.isoformat()))
                continue
            if q.timestamp < prev.timestamp:
                rejects.append(Rejection(q.line, q.bond_id, Reject.SUPERSEDED, "older than accepted quote"))
                continue
            rejects.append(Rejection(prev.line, prev.bond_id, Reject.SUPERSEDED, "newer quote arrived"))
        latest[q.bond_id] = q
    return latest, rejects


def load_curve_csv(path: str | Path) -> tuple[list[float], list[float]]:
    """CSV ``tenor_years,par_yield_pct`` -> (tenors, par yields as decimals)."""
    tenors, ys = [], []
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            tenors.append(float(row["tenor_years"]))
            ys.append(float(row["par_yield_pct"]) / 100)
    return tenors, ys
