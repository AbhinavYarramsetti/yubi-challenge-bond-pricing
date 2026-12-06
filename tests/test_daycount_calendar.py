from datetime import date

import pytest

from bondengine.calendar import HolidayCalendar, Roll
from bondengine.daycount import DayCount, add_months, days_30360_us, sebi_denominator, year_fraction


# ISDA 2006 / ISDA-ICMA reference examples
def test_act_act_isda_reference():
    yf = year_fraction(DayCount.ACT_ACT_ISDA, date(2003, 11, 1), date(2004, 5, 1))
    assert yf == pytest.approx(61 / 365 + 121 / 366, abs=1e-15)  # 0.497724380567


def test_act_act_icma_reference():
    yf = year_fraction(DayCount.ACT_ACT_ICMA, date(2003, 11, 1), date(2004, 5, 1),
                       ref_start=date(2003, 11, 1), ref_end=date(2004, 5, 1), frequency=2)
    assert yf == 0.5


def test_act_360_and_365f():
    assert year_fraction(DayCount.ACT_360, date(2024, 1, 1), date(2024, 7, 1)) == 182 / 360
    assert year_fraction(DayCount.ACT_365F, date(2024, 1, 1), date(2025, 1, 1)) == 366 / 365


@pytest.mark.parametrize("d1,d2,expected", [
    (date(2024, 1, 31), date(2024, 3, 31), 60),   # D1=31->30, D2=31 & D1>=30 -> 30
    (date(2024, 1, 15), date(2024, 3, 31), 76),   # D2 stays 31 when D1 < 30
    (date(2023, 2, 28), date(2023, 8, 31), 180),  # last day of Feb -> 30
    (date(2024, 2, 29), date(2025, 2, 28), 360),  # both last-of-Feb
])
def test_30360_us_eom_rules(d1, d2, expected):
    assert days_30360_us(d1, d2) == expected


def test_30e360():
    assert year_fraction(DayCount.THIRTY_E_360, date(2024, 1, 15), date(2024, 3, 31)) == 75 / 360


def test_sebi_leap_year_denominator():
    # SEBI CIR/IMD/DF-1/122/2016: both half-years of a coupon year containing 29-Feb use 366
    # bond issued 01-Jan-2016, semi-annual (the circular's own example): coupon year 2016 is leap
    anchor = date(2018, 1, 1)
    assert sebi_denominator(date(2016, 7, 1), anchor) == 366
    assert sebi_denominator(date(2017, 1, 1), anchor) == 366
    assert sebi_denominator(date(2017, 7, 1), anchor) == 365
    # bond anchored on 01-Jul: the Jul-2015 -> Jul-2016 coupon year contains 29-Feb-2016
    assert sebi_denominator(date(2016, 1, 1), date(2018, 7, 1)) == 366
    assert sebi_denominator(date(2016, 7, 1), date(2018, 7, 1)) == 366
    assert sebi_denominator(date(2016, 10, 1), date(2018, 7, 1)) == 365


def test_year_fraction_rejects_reversed_dates():
    with pytest.raises(ValueError):
        year_fraction(DayCount.ACT_365F, date(2025, 1, 2), date(2025, 1, 1))


def test_add_months_eom():
    assert add_months(date(2024, 1, 31), 1) == date(2024, 2, 29)
    assert add_months(date(2024, 2, 29), 1, eom=True) == date(2024, 3, 31)
    assert add_months(date(2024, 3, 31), -1) == date(2024, 2, 29)


def test_calendar_rolls():
    cal = HolidayCalendar("T", frozenset({date(2026, 1, 26)}))  # Monday holiday
    sat = date(2026, 1, 24)
    assert cal.adjust(sat, Roll.FOLLOWING) == date(2026, 1, 27)
    assert cal.adjust(sat, Roll.PRECEDING) == date(2026, 1, 23)
    assert cal.adjust(sat, Roll.UNADJUSTED) == sat
    assert cal.adjust(date(2026, 5, 30), Roll.MODIFIED_FOLLOWING) == date(2026, 5, 29)  # don't cross month
