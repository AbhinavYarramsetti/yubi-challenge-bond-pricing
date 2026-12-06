"""Market-data ingestion and the end-to-end pricing pipeline.

Bad input never crashes the run: every quote produces exactly one result row with
``status`` OK or REJECTED and a machine-readable reason. Bad term sheets are rejected
at load time with the same discipline.
"""
from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from .calendar import HolidayCalendar
from .curve import ZeroCurve, z_spread
from .pricing import (PricingError, analytics, compile_bond, dirty_price, yield_from_clean)
from .termsheet import Bond, TermSheetError

QUOTE_TYPES = ("CLEAN_PRICE", "YIELD")
# Plausibility band for implied yields. Mathematically any price > 0 has a yield, but a
# 700% yield on a AAA NCD is a fat-finger, not a trade. Outside this band we reject.
YIELD_BAND = (-0.05, 0.50)


@dataclass(frozen=True)
class Quote:
    row: int
    bond_id: str
    settlement: str
    quote_type: str
    value: str


def load_calendars(folder: Path) -> dict[str, HolidayCalendar]:
    cals = {}
    if folder.exists():
        for p in sorted(folder.glob("*.json")):
            c = HolidayCalendar.from_json(p)
            cals[c.name] = c
    return cals


def load_termsheets(path: Path, calendars: dict[str, HolidayCalendar]) -> tuple[dict[str, Bond], list[dict]]:
    bonds: dict[str, Bond] = {}
    rejected: list[dict] = []
    for raw in json.loads(path.read_text()):
        try:
            b = Bond.from_dict(raw, calendars)
            if b.bond_id in bonds:
                raise TermSheetError(f"{b.bond_id}: duplicate bond_id")
            bonds[b.bond_id] = b
        except TermSheetError as e:
            rejected.append({"bond_id": raw.get("bond_id"), "reason": str(e)})
    return bonds, rejected


def load_quotes(path: Path) -> list[Quote]:
    with path.open(newline="") as fh:
        return [Quote(i + 2, r.get("bond_id", ""), r.get("settlement", ""), r.get("quote_type", "").upper(),
                      r.get("value", "")) for i, r in enumerate(csv.DictReader(fh))]


def price_quote(q: Quote, bonds: dict[str, Bond], curve: ZeroCurve | None) -> dict:
    base = {"row": q.row, "bond_id": q.bond_id, "settlement": q.settlement, "quote_type": q.quote_type,
            "input": q.value}

    def reject(reason: str) -> dict:
        return {**base, "status": "REJECTED", "reason": reason}

    b = bonds.get(q.bond_id)
    if b is None:
        return reject("UNKNOWN_BOND")
    if q.quote_type not in QUOTE_TYPES:
        return reject("BAD_QUOTE_TYPE")
    try:
        settle = date.fromisoformat(q.settlement)
    except ValueError:
        return reject("BAD_SETTLEMENT_DATE")
    try:
        v = float(q.value)
    except ValueError:
        return reject("NON_NUMERIC_VALUE")
    if not math.isfinite(v):
        return reject("NON_FINITE_VALUE")
    try:
        k = compile_bond(b, settle)
        if q.quote_type == "CLEAN_PRICE":
            if v <= 0:
                return reject("NON_POSITIVE_PRICE")
            y = yield_from_clean(k, v)
        else:
            y = v
            dirty_price(k, y)  # domain check
        if not (YIELD_BAND[0] <= y <= YIELD_BAND[1]):
            return reject(f"IMPLAUSIBLE_YIELD: {y:.4%} outside [{YIELD_BAND[0]:.0%}, {YIELD_BAND[1]:.0%}]")
        a = analytics(k, y)
        out = {**base, "status": "OK", "reason": "", **a.as_dict()}
        out["settlement"] = q.settlement
        out["yield_convention"] = b.yield_convention.value
        out["day_count"] = b.day_count.value
        if curve is not None:
            out["z_spread_bps"] = z_spread(k, a.dirty, curve) * 1e4
        return out
    except PricingError as e:
        return reject(f"PRICING_ERROR: {e}")


def run_pipeline(data_dir: Path) -> tuple[list[dict], list[dict]]:
    cals = load_calendars(data_dir / "calendars")
    bonds, rejected_ts = load_termsheets(data_dir / "termsheets.json", cals)
    curve_path = data_dir / "curve.json"
    curve = ZeroCurve.from_json(curve_path) if curve_path.exists() else None
    results = [price_quote(q, bonds, curve) for q in load_quotes(data_dir / "quotes.csv")]
    return results, rejected_ts
