"""Command line entry point.

    python -m bondengine all     --data data --out out     # pipeline + demand + benchmark (used by `make run`)
    python -m bondengine price   --data data --out out
    python -m bondengine bench   --n 50000 --out out
    python -m bondengine demand  --out out
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

from . import benchmark
from .elasticity import fit_demand, simulate_rfqs
from . import htmlreport
from .marketdata import load_calendars, load_termsheets, run_pipeline

COLS = ["row", "bond_id", "settlement", "quote_type", "input", "status", "reason", "yield_convention",
        "day_count", "ytm", "clean", "dirty", "accrued", "macaulay_duration", "modified_duration",
        "convexity", "dv01", "yield_elasticity", "z_spread_bps", "n_flows"]


def _fmt(v, nd=6):
    return f"{v:.{nd}f}" if isinstance(v, float) else str(v)


def cmd_price(data: Path, out: Path) -> dict:
    t0 = time.perf_counter()
    results, rejected_ts = run_pipeline(data)
    dt = time.perf_counter() - t0
    out.mkdir(parents=True, exist_ok=True)
    with (out / "results.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS, extrasaction="ignore")
        w.writeheader()
        w.writerows(results)
    print(f"\n== Pricing pipeline: {len(results)} quotes in {dt*1e3:.1f} ms ==")
    print(f"{'bond_id':<26}{'conv':<11}{'ytm %':>9}{'clean':>12}{'accrued':>10}{'modDur':>8}{'conv':>9}{'dv01':>8}{'Z bps':>8}")
    for r in results:
        if r["status"] == "OK":
            print(f"{r['bond_id']:<26}{r['yield_convention']:<11}{r['ytm']*100:>9.4f}{r['clean']:>12.6f}"
                  f"{r['accrued']:>10.6f}{r['modified_duration']:>8.3f}{r['convexity']:>9.2f}{r['dv01']:>8.4f}"
                  f"{r.get('z_spread_bps', float('nan')):>8.1f}")
        else:
            print(f"{r['bond_id'] or '<blank>':<26}REJECTED   row {r['row']}: {r['reason'][:70]}")
    for t in rejected_ts:
        print(f"term sheet REJECTED: {t['reason']}")
    ok = sum(r["status"] == "OK" for r in results)
    cmd_price.last = results  # kept for the HTML report
    return {"quotes": len(results), "ok": ok, "rejected": len(results) - ok,
            "termsheets_rejected": rejected_ts, "elapsed_ms": dt * 1e3}


def cmd_demand(out: Path) -> dict:
    true_eps = -350.0
    q, p, f = simulate_rfqs(2000, true_eps)
    fit = fit_demand(q, p, f)
    size = 2.5e8
    cp = fit.clearing_price(size, 100.0)
    print("\n== Price elasticity of demand (synthetic RFQ tape, true eps = -350) ==")
    print(f"estimated eps = {fit.elasticity:.1f}  (SE {fit.std_err:.1f}, 95% bootstrap CI "
          f"[{fit.ci95[0]:.1f}, {fit.ci95[1]:.1f}], R^2 {fit.r2:.3f}, n={fit.n})")
    print(f"price that clears INR {size/1e7:.0f} cr vs fair 100.0000: {cp:.4f} "
          f"({(cp/100-1)*1e4:+.1f} bp concession)")
    return {"true_elasticity": true_eps, **fit.as_dict(), "clearing_size": size, "clearing_price": cp}


def cmd_bench(n: int, out: Path) -> dict:
    print(f"\n== Benchmark on {n:,} seeded synthetic bonds ==")
    r = benchmark.run(n)
    for section in ("throughput_per_s", "scalar_latency_us", "parity"):
        print(f"[{section}]")
        for k, v in r[section].items():
            print(f"  {k:<42}{v:,.3e}" if isinstance(v, float) and (abs(v) < 1e-3 and v != 0) else
                  f"  {k:<42}{v:,.2f}" if isinstance(v, float) else f"  {k:<42}{v}")
    return r


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="bondengine")
    ap.add_argument("command", choices=["all", "price", "bench", "demand"])
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, default=Path("out"))
    ap.add_argument("--n", type=int, default=50_000)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    report = {}
    if a.command in ("all", "price"):
        report["pricing"] = cmd_price(a.data, a.out)
    if a.command in ("all", "demand"):
        report["demand"] = cmd_demand(a.out)
    if a.command in ("all", "bench"):
        report["benchmark"] = cmd_bench(a.n, a.out)
    (a.out / "report.json").write_text(json.dumps(report, indent=2, default=str))
    written = [a.out / "report.json"]
    if "pricing" in report:
        bonds, _ = load_termsheets(a.data / "termsheets.json", load_calendars(a.data / "calendars"))
        (a.out / "report.html").write_text(htmlreport.render(cmd_price.last, bonds, report))
        written += [a.out / "results.csv", a.out / "report.html"]
    print("\nWrote " + ", ".join(str(p) for p in written))
    return 0


if __name__ == "__main__":
    sys.exit(main())
