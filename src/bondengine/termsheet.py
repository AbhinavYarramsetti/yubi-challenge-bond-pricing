"""Term sheet model, validation and cash-flow schedule generation.

A term sheet is pure data. ``build_schedule`` turns it into an immutable list of
``CashFlow`` rows, each carrying both the *contractual due date* and the
*business-day-adjusted payment date*. Pricing conventions decide which one to use
(SEBI's May-2025 RFQ rule, for instance, discounts on due dates).
"""
from __future__ import annotations

import calendar as _cal
from dataclasses import dataclass, field
from datetime import date
from enum import Enum
from typing import Any

from .calendar import WEEKENDS_ONLY, HolidayCalendar, Roll
from .daycount import DayCount, add_months, parse_date, year_fraction

VALID_FREQUENCIES = (0, 1, 2, 4, 12)


class YieldConvention(str, Enum):
    STREET = "STREET"          # periodic compounding at coupon frequency, fractional first period (ICMA / Excel / RBI G-Sec)
    SEBI_XIRR = "SEBI_XIRR"    # annual-effective XIRR on ACT/365 time, due dates (Indian corporate bonds, RFQ)


class TermSheetError(ValueError):
    """Raised for an invalid or internally inconsistent term sheet."""


@dataclass(frozen=True)
class Amortization:
    due_date: date
    amount: float  # principal repaid, per 100 face


@dataclass(frozen=True)
class Bond:
    bond_id: str
    issue_date: date
    maturity_date: date
    coupon_rate: float                      # decimal, e.g. 0.0718
    frequency: int                          # coupons per year; 0 = zero coupon
    day_count: DayCount
    face: float = 100.0
    redemption: float = 100.0               # redemption amount per 100 outstanding (premium redemption allowed)
    amortization: tuple[Amortization, ...] = ()
    yield_convention: YieldConvention = YieldConvention.STREET
    coupon_roll: Roll = Roll.FOLLOWING      # SEBI: coupon on holiday -> next working day
    redemption_roll: Roll = Roll.PRECEDING  # SEBI: redemption on holiday -> previous working day
    eom: bool = False
    zero_compounding: int = 1               # compounding frequency for STREET zero-coupon yields
    final_period_simple: bool = False       # US street / Excel: simple interest in the last coupon period
    calendar: HolidayCalendar = field(default=WEEKENDS_ONLY, compare=False, repr=False)

    def __post_init__(self) -> None:
        validate(self)

    @property
    def months_per_period(self) -> int:
        return 12 // self.frequency if self.frequency else 0

    @classmethod
    def from_dict(cls, d: dict[str, Any], calendars: dict[str, HolidayCalendar] | None = None) -> "Bond":
        try:
            cal = (calendars or {}).get(d.get("calendar", "WEEKENDS"), WEEKENDS_ONLY)
            return cls(
                bond_id=str(d["bond_id"]),
                issue_date=parse_date(d["issue_date"]),
                maturity_date=parse_date(d["maturity_date"]),
                coupon_rate=float(d["coupon_rate"]),
                frequency=int(d["frequency"]),
                day_count=DayCount(d["day_count"]),
                face=float(d.get("face", 100.0)),
                redemption=float(d.get("redemption", 100.0)),
                amortization=tuple(
                    Amortization(parse_date(a["date"]), float(a["amount"])) for a in d.get("amortization", [])
                ),
                yield_convention=YieldConvention(d.get("yield_convention", "STREET")),
                coupon_roll=Roll(d.get("coupon_roll", "FOLLOWING")),
                redemption_roll=Roll(d.get("redemption_roll", "PRECEDING")),
                eom=bool(d.get("eom", False)),
                zero_compounding=int(d.get("zero_compounding", 1)),
                final_period_simple=bool(d.get("final_period_simple", False)),
                calendar=cal,
            )
        except KeyError as e:
            raise TermSheetError(f"term sheet {d.get('bond_id', '?')}: missing field {e}") from e
        except (TypeError, ValueError) as e:
            if isinstance(e, TermSheetError):
                raise
            raise TermSheetError(f"term sheet {d.get('bond_id', '?')}: {e}") from e


def validate(b: Bond) -> None:
    def fail(msg: str) -> None:
        raise TermSheetError(f"{b.bond_id}: {msg}")

    if b.maturity_date <= b.issue_date:
        fail("maturity must be after issue date")
    if b.frequency not in VALID_FREQUENCIES:
        fail(f"frequency must be one of {VALID_FREQUENCIES}")
    if not (0.0 <= b.coupon_rate < 1.0):
        fail("coupon_rate must be a decimal in [0, 1)")
    if b.frequency == 0 and b.coupon_rate != 0.0:
        fail("zero-coupon bond (frequency 0) must have coupon_rate 0")
    if not (b.face > 0 and b.redemption > 0):
        fail("face and redemption must be positive")
    if b.zero_compounding not in (1, 2, 4, 12):
        fail("zero_compounding must be 1, 2, 4 or 12")
    if b.amortization:
        if b.frequency == 0:
            fail("amortization requires a coupon-bearing bond")
        total = sum(a.amount for a in b.amortization)
        if any(a.amount <= 0 for a in b.amortization):
            fail("amortization amounts must be positive")
        if total >= 100.0 - 1e-12:
            fail("amortization before maturity must leave a positive balance (final redemption is implicit)")
        dates = [a.due_date for a in b.amortization]
        if len(set(dates)) != len(dates):
            fail("duplicate amortization dates")
        coupon_dates = set(_coupon_dates(b))
        bad = [d for d in dates if d not in coupon_dates or d >= b.maturity_date]
        if bad:
            fail(f"amortization dates must be coupon dates before maturity: {bad}")


@dataclass(frozen=True)
class CashFlow:
    accrual_start: date
    accrual_end: date      # == contractual due date
    pay_date: date         # business-day adjusted
    coupon: float          # per 100 face
    principal: float       # per 100 face
    outstanding: float     # notional outstanding during the accrual period (per 100 face)
    ref_start: date        # notional regular period (for ICMA stubs)
    is_regular: bool

    @property
    def due_date(self) -> date:
        return self.accrual_end

    @property
    def amount(self) -> float:
        return self.coupon + self.principal


def _coupon_dates(b: Bond) -> list[date]:
    """Unadjusted coupon dates generated backward from maturity (short front stub)."""
    if b.frequency == 0:
        return [b.maturity_date]
    eom = b.eom and b.maturity_date.day == _cal.monthrange(b.maturity_date.year, b.maturity_date.month)[1]
    out = [b.maturity_date]
    k = 1
    while True:
        d = add_months(b.maturity_date, -k * b.months_per_period, eom=eom)
        if d <= b.issue_date:
            break
        out.append(d)
        k += 1
    return sorted(out)


def build_schedule(b: Bond) -> tuple[CashFlow, ...]:
    dates = _coupon_dates(b)
    amort = {a.due_date: a.amount for a in b.amortization}
    flows: list[CashFlow] = []
    outstanding = 100.0
    start = b.issue_date
    for i, end in enumerate(dates):
        is_last = i == len(dates) - 1
        if b.frequency:
            ref_start = add_months(end, -b.months_per_period, eom=b.eom)
        else:
            ref_start = start
        regular = (ref_start == start) or b.frequency == 0
        coupon = outstanding * coupon_fraction(b, start, end, ref_start, regular) * b.coupon_rate
        if is_last:
            principal = outstanding * b.redemption / 100.0
        else:
            principal = amort.get(end, 0.0)
        roll = b.redemption_roll if is_last else b.coupon_roll
        pay = b.calendar.adjust(end, roll)
        flows.append(CashFlow(start, end, pay, coupon, principal, outstanding, ref_start, regular))
        outstanding -= 0.0 if is_last else principal
        start = end
    return tuple(flows)


def coupon_fraction(b: Bond, start: date, end: date, ref_start: date, regular: bool) -> float:
    """Year fraction for the coupon of a whole accrual period [start, end]."""
    return accrual_fraction(b, start, end, end, ref_start, regular)


def accrual_fraction(b: Bond, start: date, upto: date, end: date, ref_start: date, regular: bool) -> float:
    """Year fraction accrued from period start to ``upto`` inside period [start, end].

    Guarantees: 0 at upto == start; equals the full-period coupon fraction at upto == end.
    """
    if b.frequency == 0:
        return 0.0
    dc = b.day_count
    if upto == start:
        return 0.0
    if dc is DayCount.ACT_ACT_ICMA:
        return year_fraction(dc, start, upto, ref_start=ref_start, ref_end=end, frequency=b.frequency)
    if dc.is_thirty_360:
        if regular and upto == end:
            return 1.0 / b.frequency
        return year_fraction(dc, start, upto)
    if dc is DayCount.ACT_ACT_SEBI:
        return year_fraction(dc, start, upto, ref_end=end, anchor=b.maturity_date)
    return year_fraction(dc, start, upto)
