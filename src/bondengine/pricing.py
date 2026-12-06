"""Scalar pricing: compile a term sheet into a cash-flow kernel, then evaluate it.

Architecture ("compile once, evaluate many"):

    Bond + settlement date --compile()--> Kernel(cf[], e[], m, simple, accrued)

Every yield convention reduces to one closed form

    dirty(y) = sum_k cf_k * (1 + y/m) ** (-e_k)          (compounded)
    dirty(y) = sum_k cf_k / (1 + y/m * e_k)               (simple, final-period money-market)

so all convention logic (day counts, stubs, holidays, amortization) lives in the
compiler, and the hot path is branch-free arithmetic that vectorizes (see batch.py).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date
from functools import lru_cache

import numpy as np

from .daycount import DayCount, day_count_days
from .termsheet import Bond, YieldConvention, accrual_fraction, build_schedule


class PricingError(ValueError):
    pass


class YieldNotFound(PricingError):
    pass


@dataclass(frozen=True)
class Kernel:
    bond_id: str
    settlement: date
    cf: np.ndarray        # future cash-flow amounts per 100 face
    e: np.ndarray         # discount exponents (in compounding periods)
    t_years: np.ndarray   # ACT/365 time to each flow (for Macaulay duration reporting)
    m: int                # compounding periods per year
    simple: bool          # True -> simple-interest discounting (single remaining flow, US street)
    accrued: float        # accrued interest per 100 face
    outstanding: float    # notional outstanding at settlement per 100 face

    @property
    def n(self) -> int:
        return int(self.cf.size)


@lru_cache(maxsize=65536)
def _schedule(b: Bond):
    return build_schedule(b)


def compile_bond(b: Bond, settlement: date) -> Kernel:
    if settlement < b.issue_date:
        raise PricingError(f"{b.bond_id}: settlement {settlement} before issue {b.issue_date}")
    if settlement >= b.maturity_date:
        raise PricingError(f"{b.bond_id}: settlement {settlement} on/after maturity {b.maturity_date}")
    flows = _schedule(b)
    future = [f for f in flows if f.due_date > settlement]
    cur = future[0]  # period containing settlement
    accrued = cur.outstanding * b.coupon_rate * accrual_fraction(
        b, cur.accrual_start, settlement, cur.accrual_end, cur.ref_start, cur.is_regular
    )
    cf = np.array([f.amount for f in future], dtype=np.float64)
    t_years = np.array([(f.due_date - settlement).days / 365.0 for f in future])

    if b.yield_convention is YieldConvention.SEBI_XIRR:
        # SEBI (May-2025 RFQ circular): discount on scheduled due dates, annual-effective, ACT/365.
        return Kernel(b.bond_id, settlement, cf, t_years.copy(), t_years, 1, False, accrued, cur.outstanding)

    if b.frequency == 0:
        m = b.zero_compounding
        if b.day_count.is_thirty_360:
            yrs = day_count_days(b.day_count, settlement, b.maturity_date) / 360.0
        elif b.day_count is DayCount.ACT_360:
            yrs = (b.maturity_date - settlement).days / 360.0
        else:
            yrs = (b.maturity_date - settlement).days / 365.0
        return Kernel(b.bond_id, settlement, cf, np.array([m * yrs]), t_years, m, False, accrued, cur.outstanding)

    # STREET: fractional first period w = DSC / E, then whole periods.
    m = b.frequency
    if b.day_count.is_thirty_360:
        E = 360.0 / m
        A = day_count_days(b.day_count, cur.ref_start if not cur.is_regular else cur.accrual_start, settlement)
        dsc = E - A
    else:
        E = float((cur.accrual_end - cur.ref_start).days)
        dsc = float((cur.accrual_end - settlement).days)
    w = dsc / E
    e = w + np.arange(len(future), dtype=np.float64)
    simple = bool(b.final_period_simple and len(future) == 1)
    return Kernel(b.bond_id, settlement, cf, e, t_years, m, simple, accrued, cur.outstanding)


# ---------------------------------------------------------------- evaluation

def _check_yield(k: Kernel, y: float) -> None:
    if not math.isfinite(y) or 1.0 + y / k.m <= 0.0:
        raise PricingError(f"{k.bond_id}: yield {y} outside domain (1 + y/m must be > 0)")


def dirty_price(k: Kernel, y: float) -> float:
    _check_yield(k, y)
    base = 1.0 + y / k.m
    if k.simple:
        return float(np.sum(k.cf / (1.0 + y / k.m * k.e)))
    return float(np.sum(k.cf * base ** (-k.e)))


def clean_price(k: Kernel, y: float) -> float:
    return dirty_price(k, y) - k.accrued


def _derivs(k: Kernel, y: float) -> tuple[float, float, float]:
    """(P, dP/dy, d2P/dy2) of the dirty price."""
    if k.simple:
        den = 1.0 + y / k.m * k.e
        a = k.e / k.m
        p = np.sum(k.cf / den)
        d1 = np.sum(-k.cf * a / den**2)
        d2 = np.sum(2.0 * k.cf * a * a / den**3)
        return float(p), float(d1), float(d2)
    base = 1.0 + y / k.m
    disc = k.cf * base ** (-k.e)
    p = disc.sum()
    d1 = np.sum(-disc * k.e / (k.m * base))
    d2 = np.sum(disc * k.e * (k.e + 1.0) / (k.m * base) ** 2)
    return float(p), float(d1), float(d2)


def yield_from_dirty(k: Kernel, dirty: float, *, tol: float = 1e-12, max_iter: int = 200) -> float:
    """Safeguarded Newton: Newton steps inside a shrinking bracket, bisection fallback.

    Price is strictly decreasing and convex in y for positive cash flows, so the root
    is unique; the bracket guarantees convergence for any feasible price.
    """
    if not math.isfinite(dirty) or dirty <= 0.0:
        raise YieldNotFound(f"{k.bond_id}: dirty price must be positive and finite, got {dirty}")
    lo = -k.m * (1.0 - 1e-9) + 1e-12  # just inside the domain
    lo = max(lo, -0.5)  # -50% floor: far below any observed negative yield
    hi = 10.0  # 1000% -- beyond any distressed level we accept
    f_lo = dirty_price(k, lo) - dirty
    f_hi = dirty_price(k, hi) - dirty
    if f_lo < 0 or f_hi > 0:
        raise YieldNotFound(f"{k.bond_id}: price {dirty:.6f} implies a yield outside [{lo:.2%}, {hi:.0%}]")
    # starting guess: current yield-ish
    y = min(max((k.cf.sum() / dirty - 1.0) / max(k.e[-1] / k.m, 1e-6), lo + 1e-6), hi - 1e-6)
    for _ in range(max_iter):
        p, d1, _ = _derivs(k, y)
        f = p - dirty
        if abs(f) <= tol * max(1.0, dirty):
            return y
        if f > 0:
            lo = y
        else:
            hi = y
        step_ok = d1 < 0
        y_new = y - f / d1 if step_ok else 0.5 * (lo + hi)
        if not (lo < y_new < hi):
            y_new = 0.5 * (lo + hi)
        if abs(y_new - y) < 1e-16:
            return y_new
        y = y_new
    raise YieldNotFound(f"{k.bond_id}: no convergence after {max_iter} iterations")


def yield_from_clean(k: Kernel, clean: float, **kw) -> float:
    return yield_from_dirty(k, clean + k.accrued, **kw)


@dataclass(frozen=True)
class Analytics:
    bond_id: str
    settlement: date
    ytm: float
    clean: float
    dirty: float
    accrued: float
    macaulay_duration: float   # years
    modified_duration: float   # years
    convexity: float           # years^2
    dv01: float                # price change per 1bp, per 100 face
    yield_elasticity: float    # (dP/P) / (dy/y)
    n_flows: int

    def as_dict(self) -> dict:
        d = self.__dict__.copy()
        d["settlement"] = self.settlement.isoformat()
        return d


def analytics(k: Kernel, y: float) -> Analytics:
    p, d1, d2 = _derivs(k, y)
    mod = -d1 / p
    conv = d2 / p
    if k.simple:
        mac = float(np.sum(k.t_years * k.cf / (1.0 + y / k.m * k.e)) / p)
    else:
        mac = mod * (1.0 + y / k.m)
    return Analytics(
        bond_id=k.bond_id, settlement=k.settlement, ytm=y, clean=p - k.accrued, dirty=p,
        accrued=k.accrued, macaulay_duration=mac, modified_duration=mod, convexity=conv,
        dv01=-d1 * 1e-4, yield_elasticity=d1 * y / p if p else float("nan"), n_flows=k.n,
    )
