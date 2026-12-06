"""Seeded random bond universe for stress tests, property tests and benchmarks.

Generated out-of-sample on every run (seed is a parameter), so nothing in the engine
can be tuned to a fixed dataset.
"""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np

from .daycount import DayCount
from .termsheet import Amortization, Bond, YieldConvention, _coupon_dates

DCS = list(DayCount)


def random_bond(rng: np.random.Generator, i: int) -> tuple[Bond, date]:
    issue = date(2015, 1, 1) + timedelta(days=int(rng.integers(0, 3650)))
    tenor_days = int(rng.integers(120, 30 * 365))
    maturity = issue + timedelta(days=tenor_days)
    freq = int(rng.choice([0, 1, 2, 4, 12], p=[0.1, 0.25, 0.4, 0.15, 0.1]))
    dc = DCS[int(rng.integers(0, len(DCS)))]
    conv = YieldConvention.SEBI_XIRR if rng.random() < 0.35 else YieldConvention.STREET
    rate = 0.0 if freq == 0 else float(np.round(rng.uniform(0.0, 0.15), 4))
    redemption = float(rng.choice([100.0, 100.0, 100.0, 105.0, 120.0]))
    bond = Bond(f"SYN{i:07d}", issue, maturity, rate, freq, dc, redemption=redemption,
                yield_convention=conv, final_period_simple=bool(rng.random() < 0.3),
                zero_compounding=int(rng.choice([1, 2])), eom=bool(rng.random() < 0.2))
    if freq and rng.random() < 0.15:
        cds = [d for d in _coupon_dates(bond) if d < maturity]
        if len(cds) >= 3:
            picks = sorted(rng.choice(len(cds), size=2, replace=False))
            amort = tuple(Amortization(cds[j], 20.0) for j in picks)
            bond = Bond(bond.bond_id, issue, maturity, rate, freq, dc, redemption=redemption,
                        amortization=amort, yield_convention=conv,
                        final_period_simple=bond.final_period_simple, eom=bond.eom)
    settle = issue + timedelta(days=int(rng.integers(0, tenor_days)))
    return bond, settle


def universe(n: int, seed: int = 2026) -> list[tuple[Bond, date]]:
    rng = np.random.default_rng(seed)
    return [random_bond(rng, i) for i in range(n)]
