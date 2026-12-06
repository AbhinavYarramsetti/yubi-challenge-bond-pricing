"""Golden-value parity and targeted edge cases."""
from datetime import date
from decimal import Decimal

import numpy as np
import pytest

from bondengine import (Amortization, Bond, DayCount, PricingError, TermSheetError, YieldConvention,
                        YieldNotFound, analytics, build_schedule, clean_price, compile_bond, dirty_price,
                        yield_from_clean, yield_from_dirty)
from bondengine.calendar import HolidayCalendar, Roll
from bondengine.reference import reference_accrued, reference_dirty_price


def excel_bond(issue, mat):
    return Bond("XL", issue, mat, 0.0575, 2, DayCount.THIRTY_360_US, final_period_simple=True)


# ---- exact numerical parity with Microsoft Excel's documented examples -------------
def test_excel_price_parity():
    k = compile_bond(excel_bond(date(2007, 11, 15), date(2017, 11, 15)), date(2008, 2, 15))
    assert round(clean_price(k, 0.065), 8) == 94.63436162


def test_excel_yield_parity():
    k = compile_bond(excel_bond(date(2006, 11, 15), date(2016, 11, 15)), date(2008, 2, 15))
    assert yield_from_clean(k, 95.04287) == pytest.approx(0.065, abs=1e-7)


def test_excel_last_period_simple_interest():
    # single remaining coupon: Excel uses money-market (simple) discounting
    b = excel_bond(date(2007, 11, 15), date(2017, 11, 15))
    k = compile_bond(b, date(2017, 8, 15))
    assert k.simple and k.n == 1
    # DSR/E = 90/180; dirty = 102.875 / (1 + 0.5 * 0.065/2)
    assert dirty_price(k, 0.065) == pytest.approx(102.875 / (1 + 0.5 * 0.0325), abs=1e-12)


# ---- textbook identities ------------------------------------------------------------
@pytest.mark.parametrize("dc", [DayCount.THIRTY_360_US, DayCount.ACT_ACT_ICMA])
def test_par_bond_on_coupon_date_prices_at_par(dc):
    b = Bond("P", date(2020, 1, 15), date(2030, 1, 15), 0.07, 2, dc)
    k = compile_bond(b, date(2024, 7, 15))
    assert k.accrued == 0.0
    assert clean_price(k, 0.07) == pytest.approx(100.0, abs=1e-12)


def test_sebi_xirr_par_annual_bond():
    # annual coupon, annual-effective yield: price is par on a coupon date only when every
    # period has 365 days; in a leap coupon-year the 366/365 mismatch is real and expected.
    b = Bond("S", date(2021, 3, 15), date(2027, 3, 15), 0.08, 1, DayCount.ACT_ACT_SEBI,
             yield_convention=YieldConvention.SEBI_XIRR)
    k = compile_bond(b, date(2025, 3, 15))
    assert clean_price(k, 0.08) == pytest.approx(100.0, abs=1e-12)


def test_zero_coupon_closed_form():
    b = Bond("Z", date(2025, 1, 1), date(2030, 1, 1), 0.0, 0, DayCount.ACT_365F, redemption=100)
    s = date(2025, 1, 1)
    k = compile_bond(b, s)
    yrs = (b.maturity_date - s).days / 365
    assert dirty_price(k, 0.08) == pytest.approx(100 / 1.08**yrs, rel=1e-15)


def test_sebi_coupon_amounts_use_366_in_leap_year():
    b = Bond("L", date(2015, 7, 1), date(2018, 7, 1), 0.10, 2, DayCount.ACT_ACT_SEBI,
             yield_convention=YieldConvention.SEBI_XIRR)
    sched = build_schedule(b)
    c = {f.due_date: f.coupon for f in sched}
    assert c[date(2016, 1, 1)] == pytest.approx(10 * 184 / 366)
    assert c[date(2016, 7, 1)] == pytest.approx(10 * 182 / 366)
    assert c[date(2017, 7, 1)] == pytest.approx(10 * 181 / 365)


def test_holiday_rolls_sebi_style_and_due_date_discounting():
    # maturity Sun 2028-01-09 (+ holiday Mon) -> redemption paid PRECEDING; coupon FOLLOWING
    cal = HolidayCalendar("X", frozenset({date(2027, 7, 12)}))
    b = Bond("H", date(2025, 1, 9), date(2028, 1, 9), 0.09, 2, DayCount.ACT_ACT_SEBI,
             yield_convention=YieldConvention.SEBI_XIRR, calendar=cal)
    sched = build_schedule(b)
    last = sched[-1]
    assert last.due_date == date(2028, 1, 9) and last.pay_date == date(2028, 1, 7)
    jul = next(f for f in sched if f.due_date == date(2027, 7, 9))
    assert jul.pay_date == date(2027, 7, 9)  # Friday, business day
    sat = next(f for f in sched if f.due_date == date(2026, 1, 9))
    assert sat.pay_date == date(2026, 1, 9)
    # SEBI May-2025: price is independent of the holiday calendar (discount on due dates)
    plain = Bond("H", date(2025, 1, 9), date(2028, 1, 9), 0.09, 2, DayCount.ACT_ACT_SEBI,
                 yield_convention=YieldConvention.SEBI_XIRR)
    s = date(2026, 3, 3)
    assert dirty_price(compile_bond(b, s), 0.085) == dirty_price(compile_bond(plain, s), 0.085)


def test_icma_short_first_stub():
    b = Bond("ST", date(2025, 2, 10), date(2030, 6, 30), 0.0625, 2, DayCount.ACT_ACT_ICMA, eom=True)
    first = build_schedule(b)[0]
    assert not first.is_regular
    assert first.accrual_end == date(2025, 6, 30)
    assert first.coupon == pytest.approx(6.25 * (date(2025, 6, 30) - date(2025, 2, 10)).days / (2 * 181))


def test_amortizing_principal_conservation_and_coupon_on_outstanding():
    b = Bond("A", date(2024, 6, 30), date(2028, 6, 30), 0.091, 4, DayCount.ACT_ACT_SEBI,
             amortization=(Amortization(date(2026, 6, 30), 25), Amortization(date(2027, 6, 30), 25)), eom=True)
    s = build_schedule(b)
    assert sum(f.principal for f in s) == pytest.approx(100.0, abs=1e-12)
    after = next(f for f in s if f.accrual_start == date(2026, 6, 30))
    assert after.outstanding == 75.0


def test_premium_redemption():
    b = Bond("R", date(2025, 1, 1), date(2028, 1, 1), 0.0, 0, DayCount.ACT_365F, redemption=130)
    assert build_schedule(b)[-1].principal == 130.0


# ---- validation / adversarial inputs -----------------------------------------------
@pytest.mark.parametrize("kw", [
    dict(maturity_date=date(2019, 1, 1)),
    dict(frequency=3),
    dict(coupon_rate=-0.01),
    dict(coupon_rate=1.5),
    dict(face=0.0),
    dict(amortization=(Amortization(date(2022, 1, 15), 120.0),)),
    dict(amortization=(Amortization(date(2022, 2, 3), 10.0),)),  # not a coupon date
])
def test_invalid_termsheets_rejected(kw):
    base = dict(bond_id="B", issue_date=date(2020, 1, 15), maturity_date=date(2025, 1, 15),
                coupon_rate=0.07, frequency=2, day_count=DayCount.THIRTY_360_US)
    base.update(kw)
    with pytest.raises(TermSheetError):
        Bond(**base)


def test_settlement_outside_life_rejected():
    b = Bond("B", date(2020, 1, 15), date(2025, 1, 15), 0.07, 2, DayCount.THIRTY_360_US)
    with pytest.raises(PricingError):
        compile_bond(b, date(2025, 1, 15))
    with pytest.raises(PricingError):
        compile_bond(b, date(2019, 12, 31))


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf"), 1e9])
def test_infeasible_prices_raise(bad):
    k = compile_bond(Bond("B", date(2020, 1, 15), date(2030, 1, 15), 0.07, 2, DayCount.THIRTY_360_US),
                     date(2024, 3, 1))
    with pytest.raises(YieldNotFound):
        yield_from_dirty(k, bad)


def test_yield_domain_guard():
    k = compile_bond(Bond("B", date(2020, 1, 15), date(2030, 1, 15), 0.07, 2, DayCount.THIRTY_360_US),
                     date(2024, 3, 1))
    with pytest.raises(PricingError):
        dirty_price(k, -2.5)  # 1 + y/2 <= 0


def test_negative_yields_supported():
    k = compile_bond(Bond("N", date(2020, 1, 15), date(2030, 1, 15), 0.001, 1, DayCount.ACT_ACT_ICMA),
                     date(2024, 3, 1))
    p = dirty_price(k, -0.005)
    assert yield_from_dirty(k, p) == pytest.approx(-0.005, abs=1e-11)


def test_settlement_one_day_before_maturity():
    b = Bond("E", date(2020, 1, 15), date(2025, 1, 15), 0.07, 2, DayCount.THIRTY_360_US)
    k = compile_bond(b, date(2025, 1, 14))
    a = analytics(k, 0.07)
    assert 0 < a.modified_duration < 1 / 360 + 1e-9
    assert yield_from_dirty(k, a.dirty) == pytest.approx(0.07, abs=1e-6)


def test_reference_matches_on_sample_bond():
    b = Bond("G", date(2023, 8, 14), date(2033, 8, 14), 0.0718, 2, DayCount.THIRTY_360_US)
    s = date(2026, 12, 7)
    k = compile_bond(b, s)
    assert abs(Decimal(repr(dirty_price(k, 0.0655))) - reference_dirty_price(b, s, 0.0655)) < Decimal("1e-11")
    assert abs(Decimal(repr(k.accrued)) - reference_accrued(b, s)) < Decimal("1e-12")


def test_analytics_match_finite_differences():
    k = compile_bond(Bond("F", date(2023, 8, 14), date(2043, 8, 14), 0.0718, 2, DayCount.THIRTY_360_US),
                     date(2026, 12, 7))
    y, h = 0.0712, 1e-5
    a = analytics(k, y)
    up, dn = dirty_price(k, y + h), dirty_price(k, y - h)
    assert a.modified_duration == pytest.approx(-(up - dn) / (2 * h) / a.dirty, rel=1e-7)
    assert a.convexity == pytest.approx((up - 2 * a.dirty + dn) / h**2 / a.dirty, rel=1e-4)
    assert a.yield_elasticity == pytest.approx(-a.modified_duration * y, rel=1e-12)
    assert np.isfinite(a.dv01) and a.dv01 > 0


def test_roll_enum_roundtrip():
    assert Roll("FOLLOWING") is Roll.FOLLOWING
