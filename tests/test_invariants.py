"""Property-based invariant suite (Hypothesis) over randomly generated term sheets.

Each test states a law that must hold for *every* valid bond and settlement date, not
for a handful of hand-picked examples. Hypothesis searches for counter-examples and
shrinks any failure to a minimal reproducer.
"""
from datetime import date
from decimal import Decimal

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from bondengine import analytics, build_schedule, compile_bond, dirty_price, yield_from_dirty
from bondengine import batch
from bondengine.reference import reference_dirty_price
from bondengine.synthetic import random_bond, universe

SETTINGS = settings(max_examples=300, deadline=None, suppress_health_check=[HealthCheck.too_slow])

bond_and_settle = st.integers(0, 2**32 - 1).map(lambda s: random_bond(np.random.default_rng(s), s))
yields = st.floats(-0.02, 0.30, allow_nan=False)


@SETTINGS
@given(bond_and_settle)
def test_schedule_invariants(bs):
    b, _ = bs
    s = build_schedule(b)
    assert s[0].accrual_start == b.issue_date and s[-1].due_date == b.maturity_date
    for a, c in zip(s, s[1:]):
        assert a.accrual_end == c.accrual_start            # contiguous, no gaps / overlaps
        assert a.due_date < c.due_date                     # strictly increasing
    assert all(f.coupon >= 0 and f.principal >= 0 for f in s)
    principal_par = sum(f.principal for f in s[:-1]) + s[-1].outstanding
    assert principal_par == pytest.approx(100.0, abs=1e-9)  # principal conservation


@SETTINGS
@given(bond_and_settle, yields)
def test_price_yield_roundtrip(bs, y):
    b, settle = bs
    k = compile_bond(b, settle)
    p = dirty_price(k, y)
    y2 = yield_from_dirty(k, p)
    assert dirty_price(k, y2) == pytest.approx(p, rel=1e-11, abs=1e-11)


@SETTINGS
@given(bond_and_settle, yields, st.floats(1e-4, 0.05))
def test_price_strictly_decreasing_and_convex(bs, y, dy):
    k = compile_bond(*bs)
    p0, p1, p2 = dirty_price(k, y), dirty_price(k, y + dy), dirty_price(k, y + 2 * dy)
    assert p1 < p0
    assert p0 - 2 * p1 + p2 >= -1e-9 * p0  # convexity (positive cash flows)


@SETTINGS
@given(bond_and_settle, yields)
def test_accrued_bounds_and_dirty_clean_identity(bs, y):
    b, settle = bs
    k = compile_bond(b, settle)
    cur = next(f for f in build_schedule(b) if f.due_date > settle)
    assert 0.0 <= k.accrued <= cur.coupon + 1e-12
    a = analytics(k, y)
    assert a.dirty == pytest.approx(a.clean + a.accrued, abs=1e-12)


@SETTINGS
@given(bond_and_settle, yields)
def test_risk_measures_sane(bs, y):
    b, settle = bs
    k = compile_bond(b, settle)
    a = analytics(k, y)
    assert a.modified_duration > 0 and a.convexity > 0 and a.dv01 > 0
    # Macaulay duration is a PV-weighted average time, so it can never exceed the time to the
    # last flow, measured in the convention's own time unit (periods / m), not ACT/365.
    horizon = k.t_years[-1] if k.simple else k.e[-1] / k.m
    assert a.macaulay_duration <= horizon * (1 + 1e-12)


@settings(max_examples=60, deadline=None)
@given(bond_and_settle, yields)
def test_float_engine_matches_decimal50_reference(bs, y):
    b, settle = bs
    k = compile_bond(b, settle)
    fast = Decimal(repr(dirty_price(k, y)))
    ref = reference_dirty_price(b, settle, Decimal(repr(y)))
    assert abs(fast - ref) <= Decimal("1e-9") * max(Decimal(1), ref)


def test_vector_engine_matches_scalar_and_is_order_invariant():
    uni = universe(3000, seed=99)
    rng = np.random.default_rng(5)
    y = rng.uniform(-0.01, 0.25, len(uni))
    ks = [compile_bond(b, s) for b, s in uni]
    kb = batch.KernelBatch.pack(ks)
    v = batch.dirty_prices(kb, y)
    s = np.array([dirty_price(k, yy) for k, yy in zip(ks, y)])
    assert np.max(np.abs(v - s)) < 1e-10
    yb, ok = batch.yields_from_dirty(kb, v)
    assert ok.all()
    assert np.max(np.abs(batch.dirty_prices(kb, yb) - v)) < 1e-9
    perm = rng.permutation(len(uni))
    kp = batch.KernelBatch.pack([ks[i] for i in perm])
    assert np.array_equal(batch.dirty_prices(kp, y[perm]), v[perm])  # bit-identical


def test_vector_engine_flags_infeasible_rows_without_poisoning_others():
    uni = universe(50, seed=3)
    ks = [compile_bond(b, s) for b, s in uni]
    kb = batch.KernelBatch.pack(ks)
    good = batch.dirty_prices(kb, np.full(50, 0.07))
    bad = good.copy()
    bad[[0, 7, 13]] = [np.nan, -1.0, 1e12]
    y, ok = batch.yields_from_dirty(kb, bad)
    assert not ok[[0, 7, 13]].any() and np.isnan(y[[0, 7, 13]]).all()
    mask = np.ones(50, bool)
    mask[[0, 7, 13]] = False
    assert ok[mask].all() and np.allclose(y[mask], 0.07, atol=1e-9)


def test_determinism_same_seed_same_universe():
    a = [(b.bond_id, b.maturity_date, s) for b, s in universe(200, seed=1)]
    b = [(b.bond_id, b.maturity_date, s) for b, s in universe(200, seed=1)]
    assert a == b and date(2015, 1, 1) <= min(x[2] for x in a)
