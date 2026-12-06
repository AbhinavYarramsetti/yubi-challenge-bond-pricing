from datetime import date
from pathlib import Path

import numpy as np
import pytest

from bondengine import Bond, DayCount, compile_bond
from bondengine.curve import ZeroCurve, z_spread
from bondengine.elasticity import fit_demand, simulate_rfqs
from bondengine.marketdata import Quote, price_quote, run_pipeline

DATA = Path(__file__).resolve().parents[1] / "data"


def test_pipeline_one_result_per_quote_and_never_crashes():
    results, rejected = run_pipeline(DATA)
    n_quotes = sum(1 for _ in (DATA / "quotes.csv").open()) - 1
    assert len(results) == n_quotes
    assert all(r["status"] in ("OK", "REJECTED") for r in results)
    reasons = {r["reason"].split(":")[0] for r in results if r["status"] == "REJECTED"}
    assert {"UNKNOWN_BOND", "NON_POSITIVE_PRICE", "NON_FINITE_VALUE", "BAD_SETTLEMENT_DATE",
            "BAD_QUOTE_TYPE", "PRICING_ERROR", "IMPLAUSIBLE_YIELD"} <= reasons
    assert [t["bond_id"] for t in rejected] == ["BAD-TERMSHEET"]


def test_pipeline_excel_row():
    results, _ = run_pipeline(DATA)
    xl = next(r for r in results if r["bond_id"] == "EXCEL-PRICE-EXAMPLE")
    assert round(xl["clean"], 8) == 94.63436162


def test_quote_value_garbage():
    b = Bond("G", date(2020, 1, 1), date(2030, 1, 1), 0.07, 2, DayCount.THIRTY_360_US)
    r = price_quote(Quote(2, "G", "2025-01-01", "YIELD", "abc"), {"G": b}, None)
    assert r["status"] == "REJECTED" and r["reason"] == "NON_NUMERIC_VALUE"


def test_z_spread_zero_on_curve_priced_bond():
    curve = ZeroCurve(np.array([0.5, 1, 5, 10]), np.array([0.05, 0.055, 0.06, 0.065]))
    k = compile_bond(Bond("Z", date(2024, 1, 1), date(2032, 1, 1), 0.06, 2, DayCount.ACT_ACT_ICMA),
                     date(2025, 3, 3))
    fair = float(np.sum(k.cf * curve.discount(k.t_years)))
    assert abs(z_spread(k, fair, curve)) < 1e-12
    bumped = float(np.sum(k.cf * curve.discount(k.t_years, 0.0125)))
    assert z_spread(k, bumped, curve) == pytest.approx(0.0125, abs=1e-12)


def test_curve_validation():
    with pytest.raises(ValueError):
        ZeroCurve(np.array([1.0, 1.0]), np.array([0.05, 0.06]))


def test_demand_elasticity_recovers_truth():
    for true in (-150.0, -600.0):
        fit = fit_demand(*simulate_rfqs(3000, true, seed=42))
        assert fit.ci95[0] <= true <= fit.ci95[1]
        assert fit.elasticity == pytest.approx(true, rel=0.05)


def test_clearing_price_monotone_in_size():
    fit = fit_demand(*simulate_rfqs(1000, -300.0))
    prices = [fit.clearing_price(q, 100.0) for q in (1e7, 5e7, 2.5e8, 1e9)]
    assert all(a > b for a, b in zip(prices, prices[1:]))  # bigger size -> bigger concession


def test_demand_fit_rejects_unidentifiable_data():
    q = np.full(50, 1e7)
    p = np.full(50, 100.0)
    with pytest.raises(ValueError):
        fit_demand(q, p, p)
    with pytest.raises(ValueError):
        fit_demand(q[:5], p[:5], p[:5])
