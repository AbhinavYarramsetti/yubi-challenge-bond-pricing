"""Zero curve + Z-spread (spread over the sovereign curve that reprices the bond)."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .pricing import Kernel, PricingError


@dataclass(frozen=True)
class ZeroCurve:
    """Continuously-compounded zero rates, linear in rate, flat extrapolation."""
    tenors: np.ndarray
    rates: np.ndarray
    name: str = "curve"

    def __post_init__(self):
        if self.tenors.ndim != 1 or self.tenors.size != self.rates.size or self.tenors.size == 0:
            raise ValueError("curve tenors/rates must be equal-length 1-D arrays")
        if np.any(np.diff(self.tenors) <= 0):
            raise ValueError("curve tenors must be strictly increasing")
        if not np.all(np.isfinite(self.rates)):
            raise ValueError("curve rates must be finite")

    def zero(self, t: np.ndarray) -> np.ndarray:
        return np.interp(t, self.tenors, self.rates)

    def discount(self, t: np.ndarray, spread: float = 0.0) -> np.ndarray:
        return np.exp(-(self.zero(t) + spread) * t)

    @classmethod
    def from_json(cls, path: str | Path) -> "ZeroCurve":
        raw = json.loads(Path(path).read_text())
        return cls(np.array(raw["tenors"], float), np.array(raw["zero_rates"], float), raw.get("name", "curve"))


def z_spread(k: Kernel, dirty: float, curve: ZeroCurve, *, tol: float = 1e-12) -> float:
    """Constant continuous spread z with sum cf * exp(-(r(t)+z) t) = dirty. Newton, bracketed."""
    t, cf = k.t_years, k.cf
    base = cf * curve.discount(t)
    lo, hi = -0.5, 5.0
    z = 0.0
    for _ in range(200):
        pv_vec = base * np.exp(-z * t)
        f = pv_vec.sum() - dirty
        if abs(f) <= tol * max(dirty, 1.0):
            return z
        if f > 0:
            lo = z
        else:
            hi = z
        d = -(pv_vec * t).sum()
        z_new = z - f / d if d < 0 else 0.5 * (lo + hi)
        if not (lo < z_new < hi) or not math.isfinite(z_new):
            z_new = 0.5 * (lo + hi)
        z = z_new
    raise PricingError(f"{k.bond_id}: z-spread did not converge")
