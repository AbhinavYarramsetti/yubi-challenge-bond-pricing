"""Throughput / latency / parity benchmark on a seeded synthetic universe."""
from __future__ import annotations

import platform
import time
from decimal import Decimal

import numpy as np

from . import batch
from .pricing import compile_bond, dirty_price, yield_from_dirty
from .reference import reference_dirty_price
from .synthetic import universe


def _pct(a: np.ndarray, q: float) -> float:
    return float(np.percentile(a, q))


def run(n: int = 50_000, seed: int = 2026, ref_sample: int = 300) -> dict:
    t0 = time.perf_counter()
    uni = universe(n, seed)
    t_gen = time.perf_counter() - t0
    rng = np.random.default_rng(seed + 1)
    yields = rng.uniform(-0.01, 0.20, n)

    t0 = time.perf_counter()
    kernels = [compile_bond(b, s) for b, s in uni]
    t_compile = time.perf_counter() - t0

    # scalar latency (single-bond request path)
    m = min(n, 5000)
    lat_price = np.empty(m)
    lat_yield = np.empty(m)
    scalar_dirty = np.empty(m)
    for i in range(m):
        s = time.perf_counter_ns()
        scalar_dirty[i] = dirty_price(kernels[i], yields[i])
        lat_price[i] = time.perf_counter_ns() - s
        s = time.perf_counter_ns()
        yield_from_dirty(kernels[i], scalar_dirty[i])
        lat_yield[i] = time.perf_counter_ns() - s

    # vectorized throughput
    t0 = time.perf_counter()
    kb = batch.KernelBatch.pack(kernels)
    t_pack = time.perf_counter() - t0
    t0 = time.perf_counter()
    vec_dirty = batch.dirty_prices(kb, yields)
    t_vprice = time.perf_counter() - t0
    t0 = time.perf_counter()
    y_back, ok = batch.yields_from_dirty(kb, vec_dirty)
    t_vyield = time.perf_counter() - t0

    # parity: vector vs scalar, round trip, vs 50-digit Decimal reference
    scalar_vs_vec = float(np.max(np.abs(vec_dirty[:m] - scalar_dirty)))
    roundtrip = float(np.nanmax(np.abs(y_back - yields)))
    idx = rng.choice(n, size=min(ref_sample, n), replace=False)
    ref_err = 0.0
    for i in idx:
        b, s = uni[i]
        ref = reference_dirty_price(b, s, Decimal(repr(float(yields[i]))))
        ref_err = max(ref_err, abs(float(ref - Decimal(repr(float(vec_dirty[i]))))))

    # deterministic replay: same inputs -> bit-identical outputs, regardless of row order
    perm = rng.permutation(n)
    kb_p = batch.KernelBatch.pack([kernels[i] for i in perm])
    replay_identical = bool(np.array_equal(batch.dirty_prices(kb_p, yields[perm]), vec_dirty[perm]))

    return {
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "machine": platform.machine(), "processor": platform.processor() or "n/a",
                        "seed": seed, "n_bonds": n},
        "timings_s": {"generate_universe": t_gen, "compile_termsheets": t_compile, "pack": t_pack,
                      "vector_price_all": t_vprice, "vector_yield_all": t_vyield},
        "throughput_per_s": {"compile": n / t_compile, "vector_price": n / t_vprice,
                             "vector_yield": n / t_vyield,
                             "scalar_price": 1e9 / float(np.mean(lat_price)),
                             "scalar_yield": 1e9 / float(np.mean(lat_yield))},
        "scalar_latency_us": {
            "price_p50": _pct(lat_price, 50) / 1e3, "price_p99": _pct(lat_price, 99) / 1e3,
            "yield_p50": _pct(lat_yield, 50) / 1e3, "yield_p99": _pct(lat_yield, 99) / 1e3},
        "parity": {"max_abs_vector_vs_scalar_per100": scalar_vs_vec,
                   "max_abs_yield_roundtrip": roundtrip,
                   "max_abs_vs_decimal50_reference_per100": ref_err,
                   "reference_sample": int(len(idx)),
                   "yield_converged_fraction": float(ok.mean()),
                   "order_permutation_bit_identical": replay_identical},
    }

