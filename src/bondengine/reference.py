"""Independent arbitrary-precision reference pricer (Python ``decimal``, 50 digits).

It re-derives every exponent and accrual from the schedule's *dates* using exact
integer day counts and rational arithmetic, without touching the float kernel.
Its only job is to be obviously correct and slow; tests assert the fast float64
paths (scalar and vectorized) agree with it to < 1e-9 per 100 face.
"""
from __future__ import annotations

from datetime import date
from decimal import Decimal, getcontext
from fractions import Fraction

from .daycount import DayCount, day_count_days, sebi_denominator
from .termsheet import Bond, YieldConvention, build_schedule

getcontext().prec = 50


def _accrual_frac(b: Bond, start: date, upto: date, end: date, ref_start: date, regular: bool) -> Fraction:
    if b.frequency == 0 or upto == start:
        return Fraction(0)
    dc = b.day_count
    if dc is DayCount.ACT_ACT_ICMA:
        return Fraction((upto - start).days, b.frequency * (end - ref_start).days)
    if dc.is_thirty_360:
        if regular and upto == end:
            return Fraction(1, b.frequency)
        return Fraction(day_count_days(dc, start, upto), 360)
    if dc is DayCount.ACT_ACT_SEBI:
        return Fraction((upto - start).days, sebi_denominator(end, b.maturity_date))
    if dc is DayCount.ACT_360:
        return Fraction((upto - start).days, 360)
    if dc is DayCount.ACT_365F:
        return Fraction((upto - start).days, 365)
    if dc is DayCount.ACT_ACT_ISDA:
        total = Fraction(0)
        cur = start
        while cur < upto:
            nxt = min(date(cur.year + 1, 1, 1), upto)
            ylen = 366 if (cur.year % 4 == 0 and (cur.year % 100 != 0 or cur.year % 400 == 0)) else 365
            total += Fraction((nxt - cur).days, ylen)
            cur = nxt
        return total
    raise NotImplementedError(dc)


def _D(x: Fraction | float | int) -> Decimal:
    if isinstance(x, Fraction):
        return Decimal(x.numerator) / Decimal(x.denominator)
    return Decimal(repr(x)) if isinstance(x, float) else Decimal(x)


def reference_dirty_price(b: Bond, settlement: date, y: float | Decimal) -> Decimal:
    yD = y if isinstance(y, Decimal) else Decimal(repr(y))
    rate = Fraction(repr(b.coupon_rate))
    flows = build_schedule(b)
    future = [f for f in flows if f.due_date > settlement]
    if not future:
        raise ValueError("no future flows")
    pv = Decimal(0)
    # rebuild amounts exactly from dates (do not trust the float coupon column)
    outstanding = Fraction(100)
    amounts: dict[date, Fraction] = {}
    amort = {a.due_date: Fraction(repr(a.amount)) for a in b.amortization}
    for i, f in enumerate(flows):
        last = i == len(flows) - 1
        cpn = outstanding * rate * _accrual_frac(b, f.accrual_start, f.accrual_end, f.accrual_end, f.ref_start, f.is_regular)
        prin = outstanding * Fraction(repr(b.redemption)) / 100 if last else amort.get(f.due_date, Fraction(0))
        amounts[f.due_date] = cpn + prin
        outstanding -= 0 if last else prin

    if b.yield_convention is YieldConvention.SEBI_XIRR:
        base = 1 + yD
        for f in future:
            pv += _D(amounts[f.due_date]) / base ** (Decimal((f.due_date - settlement).days) / Decimal(365))
        return pv

    if b.frequency == 0:
        m = b.zero_compounding
        if b.day_count.is_thirty_360:
            yrs = Fraction(day_count_days(b.day_count, settlement, b.maturity_date), 360)
        elif b.day_count is DayCount.ACT_360:
            yrs = Fraction((b.maturity_date - settlement).days, 360)
        else:
            yrs = Fraction((b.maturity_date - settlement).days, 365)
        return _D(amounts[b.maturity_date]) / (1 + yD / m) ** _D(m * yrs)

    m = b.frequency
    cur = future[0]
    if b.day_count.is_thirty_360:
        E = Fraction(360, m)
        w = (E - day_count_days(b.day_count, cur.ref_start, settlement)) / E
    else:
        w = Fraction((cur.accrual_end - settlement).days, (cur.accrual_end - cur.ref_start).days)
    base = 1 + yD / m
    if b.final_period_simple and len(future) == 1:
        return _D(amounts[cur.due_date]) / (1 + yD / m * _D(w))
    for k, f in enumerate(future):
        pv += _D(amounts[f.due_date]) / base ** _D(w + k)
    return pv


def reference_accrued(b: Bond, settlement: date) -> Decimal:
    flows = build_schedule(b)
    cur = next(f for f in flows if f.due_date > settlement)
    outstanding = Fraction(repr(cur.outstanding))
    return _D(outstanding * Fraction(repr(b.coupon_rate)) *
              _accrual_frac(b, cur.accrual_start, settlement, cur.accrual_end, cur.ref_start, cur.is_regular))
