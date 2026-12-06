"""Day-count conventions.

Every convention exposes two primitives:

* ``days(d1, d2)``      -> the day-count *numerator* (integer days under the convention)
* ``year_fraction(...)`` -> the accrual fraction of a year between two dates

ACT/ACT ICMA additionally needs the reference coupon period and frequency, because
its denominator is ``frequency * days_in_reference_period``.

ACT/ACT SEBI implements the Indian corporate-bond rule (SEBI circulars of 2007,
2013 and CIR/IMD/DF-1/122/2016): interest is Actual/Actual, and a coupon year that
contains 29 February uses 366 days as the denominator for *every* period inside it.
"""
from __future__ import annotations

import calendar as _cal
from datetime import date, timedelta
from enum import Enum


class DayCount(str, Enum):
    THIRTY_360_US = "30/360 US"      # a.k.a. Bond Basis / Excel basis 0 / Indian G-Sec convention
    THIRTY_E_360 = "30E/360"         # Eurobond basis
    ACT_360 = "ACT/360"
    ACT_365F = "ACT/365F"
    ACT_ACT_ISDA = "ACT/ACT ISDA"
    ACT_ACT_ICMA = "ACT/ACT ICMA"
    ACT_ACT_SEBI = "ACT/ACT SEBI"    # Indian listed corporate debt

    @property
    def is_thirty_360(self) -> bool:
        return self in (DayCount.THIRTY_360_US, DayCount.THIRTY_E_360)


def _is_last_day_of_feb(d: date) -> bool:
    return d.month == 2 and d.day == _cal.monthrange(d.year, 2)[1]


def days_30360_us(d1: date, d2: date) -> int:
    """30/360 US (NASD) with the February end-of-month rules."""
    y1, m1, dd1 = d1.year, d1.month, d1.day
    y2, m2, dd2 = d2.year, d2.month, d2.day
    if _is_last_day_of_feb(d1) and _is_last_day_of_feb(d2):
        dd2 = 30
    if _is_last_day_of_feb(d1):
        dd1 = 30
    if dd2 == 31 and dd1 >= 30:
        dd2 = 30
    if dd1 == 31:
        dd1 = 30
    return 360 * (y2 - y1) + 30 * (m2 - m1) + (dd2 - dd1)


def days_30e360(d1: date, d2: date) -> int:
    dd1 = min(d1.day, 30)
    dd2 = min(d2.day, 30)
    return 360 * (d2.year - d1.year) + 30 * (d2.month - d1.month) + (dd2 - dd1)


def _contains_feb29(start_exclusive: date, end_inclusive: date) -> bool:
    for y in range(start_exclusive.year, end_inclusive.year + 1):
        if _cal.isleap(y):
            f = date(y, 2, 29)
            if start_exclusive < f <= end_inclusive:
                return True
    return False


def add_months(d: date, months: int, eom: bool = False) -> date:
    y, m = divmod(d.month - 1 + months, 12)
    y += d.year
    m += 1
    last = _cal.monthrange(y, m)[1]
    day = last if eom else min(d.day, last)
    return date(y, m, day)


def _anniversary(anchor: date, year: int) -> date:
    try:
        return anchor.replace(year=year)
    except ValueError:  # 29-Feb anchor in a non-leap year
        return date(year, 2, 28)


def sebi_denominator(period_end: date, anchor: date | None = None) -> int:
    """SEBI Actual/Actual denominator for an accrual period ending at ``period_end``.

    SEBI CIR/IMD/DF-1/122/2016: the denominator is fixed for a *whole coupon year*
    (anniversary to anniversary of the bond's schedule anchor, normally maturity),
    irrespective of coupon frequency: 366 if that year contains 29-Feb, else 365.
    So both half-years of a leap coupon-year use 366.
    """
    anchor = anchor or period_end
    a = _anniversary(anchor, period_end.year)
    if a < period_end:
        a = _anniversary(anchor, period_end.year + 1)
    start = _anniversary(anchor, a.year - 1)
    return 366 if _contains_feb29(start, a) else 365


def day_count_days(dc: DayCount, d1: date, d2: date) -> int:
    if dc is DayCount.THIRTY_360_US:
        return days_30360_us(d1, d2)
    if dc is DayCount.THIRTY_E_360:
        return days_30e360(d1, d2)
    return (d2 - d1).days


def year_fraction(
    dc: DayCount,
    d1: date,
    d2: date,
    *,
    ref_start: date | None = None,
    ref_end: date | None = None,
    frequency: int | None = None,
    anchor: date | None = None,
) -> float:
    """Accrual year fraction between d1 and d2 (d1 <= d2)."""
    if d2 < d1:
        raise ValueError(f"year_fraction requires d1 <= d2, got {d1} > {d2}")
    if dc.is_thirty_360:
        return day_count_days(dc, d1, d2) / 360.0
    if dc is DayCount.ACT_360:
        return (d2 - d1).days / 360.0
    if dc is DayCount.ACT_365F:
        return (d2 - d1).days / 365.0
    if dc is DayCount.ACT_ACT_ISDA:
        if d1 == d2:
            return 0.0
        total = 0.0
        cur = d1
        while cur < d2:
            nxt = min(date(cur.year + 1, 1, 1), d2)
            total += (nxt - cur).days / (366.0 if _cal.isleap(cur.year) else 365.0)
            cur = nxt
        return total
    if dc is DayCount.ACT_ACT_ICMA:
        if ref_start is None or ref_end is None or not frequency:
            raise ValueError("ACT/ACT ICMA needs ref_start, ref_end and frequency")
        return (d2 - d1).days / (frequency * (ref_end - ref_start).days)
    if dc is DayCount.ACT_ACT_SEBI:
        if d1 == d2:
            return 0.0
        end = ref_end if ref_end is not None else d2
        return (d2 - d1).days / sebi_denominator(end, anchor)
    raise NotImplementedError(dc)  # pragma: no cover


def parse_date(s: str | date) -> date:
    return s if isinstance(s, date) else date.fromisoformat(s)


__all__ = [
    "DayCount", "year_fraction", "day_count_days", "add_months", "sebi_denominator",
    "days_30360_us", "days_30e360", "parse_date", "timedelta",
]
