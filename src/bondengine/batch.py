"""Vectorized batch engine: price / solve yields / risk for N bonds in lock-step.

Kernels are packed into dense (N, K) matrices padded with cf = 0, e = 0 (a padded
column contributes exactly 0 to every sum, so no masking is needed in the hot loop).
The yield solver is the same safeguarded Newton as the scalar path, run on all
rows at once with per-row brackets and a convergence mask. Rows are independent,
so results are bit-for-bit deterministic and order-invariant.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .pricing import Kernel


@dataclass
class _Bucket:
    rows: np.ndarray     # original row indices
    cf: np.ndarray       # (n, K)
    e: np.ndarray        # (n, K)
    m: np.ndarray        # (n, 1)
    simple_rows: np.ndarray  # local indices of simple-interest rows (rare)


@dataclass
class KernelBatch:
    """Kernels grouped into width buckets (next power of two of the flow count).

    Padding waste is bounded by 2x per row instead of max_flows / n_flows, which
    matters because a 30y monthly NCD has 360 flows while a 2y annual bond has 2.
    """
    ids: list[str]
    buckets: list[_Bucket]
    m: np.ndarray
    accrued: np.ndarray
    max_e_years: np.ndarray
    cf_sum: np.ndarray

    @classmethod
    def pack(cls, kernels: list[Kernel]) -> "KernelBatch":
        n = len(kernels)
        widths = np.array([1 << max(0, (k.n - 1).bit_length()) for k in kernels], dtype=np.int64)
        buckets = []
        for w in np.unique(widths):
            rows = np.nonzero(widths == w)[0]
            cf = np.zeros((rows.size, int(w)))
            e = np.zeros((rows.size, int(w)))
            for j, r in enumerate(rows):
                k = kernels[r]
                cf[j, : k.n] = k.cf
                e[j, : k.n] = k.e
            simple = np.array([kernels[r].simple for r in rows], dtype=bool)
            m = np.array([kernels[r].m for r in rows], dtype=np.float64)[:, None]
            buckets.append(_Bucket(rows, cf, e, m, np.nonzero(simple)[0]))
        return cls(
            ids=[k.bond_id for k in kernels], buckets=buckets,
            m=np.array([k.m for k in kernels], dtype=np.float64),
            accrued=np.array([k.accrued for k in kernels]),
            max_e_years=np.array([k.e.max() / k.m for k in kernels]) if n else np.zeros(0),
            cf_sum=np.array([k.cf.sum() for k in kernels]),
        )

    def __len__(self) -> int:
        return self.m.size


def _bucket_derivs(bk: _Bucket, y: np.ndarray, local: np.ndarray | None, order: int):
    cf, e, m = bk.cf, bk.e, bk.m
    if local is not None:
        cf, e, m = cf[local], e[local], m[local]
    yy = y[:, None]
    base = 1.0 + yy / m
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        disc = cf * np.exp(-e * np.log(base))
        p = disc.sum(axis=1)
        d1 = (-(disc * e).sum(axis=1) / (m[:, 0] * base[:, 0])) if order >= 1 else None
        d2 = ((disc * e * (e + 1.0)).sum(axis=1) / (m[:, 0] * base[:, 0]) ** 2) if order >= 2 else None
        # rare simple-interest rows (single remaining flow, US street): exact override
        simple_local = bk.simple_rows if local is None else np.nonzero(np.isin(local, bk.simple_rows))[0]
        if simple_local.size:
            sl = simple_local
            c, ee, mm, yv = cf[sl], e[sl], m[sl], yy[sl]
            den = 1.0 + yv / mm * ee
            p[sl] = (c / den).sum(axis=1)
            if order >= 1:
                d1[sl] = (-c * (ee / mm) / den**2).sum(axis=1)
            if order >= 2:
                d2[sl] = (2.0 * c * (ee / mm) ** 2 / den**3).sum(axis=1)
    return p, d1, d2


def _derivs(b: KernelBatch, y: np.ndarray, rows: np.ndarray | None = None, order: int = 2):
    """Evaluate (P, P', P'') for all rows, or for the subset ``rows`` (y aligned with rows)."""
    n_out = len(b) if rows is None else rows.size
    P = np.empty(n_out)
    D1 = np.empty(n_out) if order >= 1 else None
    D2 = np.empty(n_out) if order >= 2 else None
    if rows is None:
        for bk in b.buckets:
            p, d1, d2 = _bucket_derivs(bk, y[bk.rows], None, order)
            P[bk.rows] = p
            if order >= 1:
                D1[bk.rows] = d1
            if order >= 2:
                D2[bk.rows] = d2
        return P, D1, D2
    pos = np.full(len(b), -1)
    pos[rows] = np.arange(rows.size)
    for bk in b.buckets:
        sel = pos[bk.rows]
        local = np.nonzero(sel >= 0)[0]
        if local.size == 0:
            continue
        out_idx = sel[local]
        p, d1, d2 = _bucket_derivs(bk, y[out_idx], local, order)
        P[out_idx] = p
        if order >= 1:
            D1[out_idx] = d1
        if order >= 2:
            D2[out_idx] = d2
    return P, D1, D2


def dirty_prices(b: KernelBatch, y: np.ndarray) -> np.ndarray:
    return _derivs(b, np.asarray(y, dtype=np.float64), order=0)[0]


def clean_prices(b: KernelBatch, y: np.ndarray) -> np.ndarray:
    return dirty_prices(b, y) - b.accrued


def yields_from_dirty(b: KernelBatch, dirty: np.ndarray, *, tol: float = 1e-12, max_iter: int = 200):
    """Returns (yields, converged_mask). Non-convergent / infeasible rows get NaN."""
    dirty = np.asarray(dirty, dtype=np.float64)
    n = len(b)
    lo = np.maximum(-b.m * (1.0 - 1e-9) + 1e-12, -0.5)
    hi = np.full(n, 10.0)
    p_lo = _derivs(b, lo, order=0)[0] - dirty
    p_hi = _derivs(b, hi, order=0)[0] - dirty
    feasible = np.isfinite(dirty) & (dirty > 0) & ~(p_lo < 0) & ~(p_hi > 0)
    last_t = np.maximum(b.max_e_years, 1e-6)
    with np.errstate(divide="ignore", invalid="ignore"):
        y = (b.cf_sum / dirty - 1.0) / last_t
    y = np.clip(np.nan_to_num(y, nan=0.05), lo + 1e-6, hi - 1e-6)
    active = feasible.copy()
    done = np.zeros(n, dtype=bool)
    for _ in range(max_iter):
        idx = np.nonzero(active)[0]
        if idx.size == 0:
            break
        p, d1, _ = _derivs(b, y[idx], idx, order=1)
        f = p - dirty[idx]
        conv = np.abs(f) <= tol * np.maximum(1.0, dirty[idx])
        done[idx[conv]] = True
        active[idx[conv]] = False
        keep = ~conv
        idx, f, d1 = idx[keep], f[keep], d1[keep]
        lo[idx] = np.where(f > 0, y[idx], lo[idx])
        hi[idx] = np.where(f > 0, hi[idx], y[idx])
        with np.errstate(divide="ignore", invalid="ignore"):
            y_new = np.where(d1 < 0, y[idx] - f / d1, np.nan)
        bad = ~((y_new > lo[idx]) & (y_new < hi[idx]))
        y_new = np.where(bad, 0.5 * (lo[idx] + hi[idx]), y_new)
        stalled = np.abs(y_new - y[idx]) < 1e-16
        y[idx] = y_new
        done[idx[stalled]] = True
        active[idx[stalled]] = False
    out = np.where(done, y, np.nan)
    return out, done


def risk(b: KernelBatch, y: np.ndarray) -> dict[str, np.ndarray]:
    p, d1, d2 = _derivs(b, y)
    mod = -d1 / p
    return {
        "dirty": p,
        "clean": p - b.accrued,
        "modified_duration": mod,
        "convexity": d2 / p,
        "dv01": -d1 * 1e-4,
        "yield_elasticity": d1 * y / p,
    }
