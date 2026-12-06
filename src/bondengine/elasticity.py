"""Price elasticity of demand for a bond, estimated from RFQ / trade prints.

Two distinct elasticities matter to a bond desk and are kept separate on purpose:

1. *Yield elasticity of price* (pure math, in ``pricing.analytics``):
       eps_y = (dP/P) / (dy/y) = -ModDur * y

2. *Price elasticity of demand* (market microstructure, this module): how much
   investor quantity responds to the price we quote. We fit the constant-elasticity
   model on RFQ data

       ln Q_i = alpha + eps * ln(P_i / P_fair_i) + noise

   using the engine's own fair dirty price as the anchor, so the regressor is the
   *premium/discount to fair value*, not the raw price (which would confound
   elasticity with coupon and maturity). OLS gives eps with a standard error; a
   bootstrap gives a distribution-free confidence interval.

With eps in hand, the desk can answer "what price clears size Q?":
       P(Q) = P_fair * exp((ln Q - alpha) / eps)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DemandFit:
    alpha: float
    elasticity: float
    std_err: float
    r2: float
    n: int
    ci95: tuple[float, float]

    def clearing_price(self, quantity: float, fair_price: float) -> float:
        if quantity <= 0 or fair_price <= 0:
            raise ValueError("quantity and fair_price must be positive")
        if self.elasticity >= 0:
            raise ValueError("demand is not downward-sloping (elasticity >= 0); refusing to quote")
        return fair_price * float(np.exp((np.log(quantity) - self.alpha) / self.elasticity))

    def as_dict(self) -> dict:
        return {"alpha": self.alpha, "elasticity": self.elasticity, "std_err": self.std_err,
                "r2": self.r2, "n": self.n, "ci95": list(self.ci95)}


def fit_demand(quantity: np.ndarray, price: np.ndarray, fair_price: np.ndarray,
               *, n_boot: int = 500, seed: int = 7) -> DemandFit:
    q, p, f = (np.asarray(a, dtype=np.float64) for a in (quantity, price, fair_price))
    ok = np.isfinite(q) & np.isfinite(p) & np.isfinite(f) & (q > 0) & (p > 0) & (f > 0)
    q, p, f = q[ok], p[ok], f[ok]
    n = q.size
    if n < 10:
        raise ValueError(f"need at least 10 valid RFQ observations, got {n}")
    x = np.log(p / f)
    yv = np.log(q)
    if np.ptp(x) == 0:
        raise ValueError("no price variation in RFQ data: elasticity not identifiable")
    X = np.column_stack([np.ones(n), x])
    beta, *_ = np.linalg.lstsq(X, yv, rcond=None)
    resid = yv - X @ beta
    s2 = resid @ resid / (n - 2)
    cov = s2 * np.linalg.inv(X.T @ X)
    r2 = 1.0 - (resid @ resid) / np.sum((yv - yv.mean()) ** 2)
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        bb, *_ = np.linalg.lstsq(X[idx], yv[idx], rcond=None)
        boots[i] = bb[1]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return DemandFit(float(beta[0]), float(beta[1]), float(np.sqrt(cov[1, 1])), float(r2), int(n), (float(lo), float(hi)))


def simulate_rfqs(n: int, true_elasticity: float, fair: float = 100.0, alpha: float = np.log(5e7),
                  noise: float = 0.15, seed: int = 11):
    """Synthetic RFQ tape with a known elasticity (for tests and the demo)."""
    rng = np.random.default_rng(seed)
    premium = rng.normal(0.0, 0.004, n)           # quotes within ~ +-40 bp of fair, in log terms
    price = fair * np.exp(premium)
    lnq = alpha + true_elasticity * premium + rng.normal(0.0, noise, n)
    return np.exp(lnq), price, np.full(n, fair)
