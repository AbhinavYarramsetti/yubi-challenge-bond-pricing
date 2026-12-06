# yubi-challenge — High-Precision Bond Pricing Engine (Problem 1)

A deterministic, high-throughput fixed-income pricing engine built around the conventions
that actually govern the Indian debt market (SEBI Actual/Actual, SEBI holiday rolls, SEBI's
2025 RFQ yield-to-price rule, RBI G-Sec street yields) as well as global ones
(30/360, ACT/ACT ICMA/ISDA, ACT/360, ACT/365F), with **proven numerical parity** against
Microsoft Excel and an independent 50-digit `decimal` reference pricer.

## One command

```bash
make run          # docker build + run: invariant test suite -> pricing pipeline -> 50k-bond benchmark
```

Without `make` (e.g. Windows): `docker build -t yubi-bondengine . && docker run --rm yubi-bondengine`

No Docker? `make local` does the same in an isolated venv from the pinned lockfile
(≈30 s on a 2-vCPU Xeon). Plain Python, any OS (Python 3.11+):

```bash
python -m venv .venv && .venv/bin/pip install --no-deps -r requirements.lock   # Windows: .venv\Scripts\pip
PYTHONPATH=src python -m pytest -q && PYTHONPATH=src python -m bondengine all  # PowerShell: $env:PYTHONPATH="src"
```

Other entry points:

```bash
make test                                   # 60 tests incl. ~1,500 property-based cases
PYTHONPATH=src python -m bondengine price   # just price data/quotes.csv
PYTHONPATH=src python -m bondengine bench --n 200000
```

Outputs land in `out/`: `results.csv` (one row per input quote, OK or REJECTED with reason)
`report.json` (pipeline summary, demand-elasticity fit, benchmark + parity metrics) and
`report.html`, a dependency-free page with the pricing blotter, a price/yield curve per bond,
the rejected inputs and all metrics.

## What it does

| Capability | Details |
|---|---|
| Term sheets | fixed / zero coupon, frequencies 1/2/4/12, short front stubs, end-of-month rule, premium redemption, **amortizing (staggered-redemption) NCDs** |
| Day counts | 30/360 US, 30E/360, ACT/360, ACT/365F, ACT/ACT ISDA, ACT/ACT ICMA, **ACT/ACT SEBI** (366-day coupon year when it contains 29-Feb, applied to all periods of that year) |
| Calendars | holiday JSON + Following / Modified Following / Preceding; SEBI default: coupons roll forward, redemption rolls back |
| Yield conventions | `STREET` (periodic compounding, fractional first period — ICMA/Excel/RBI G-Sec, optional US money-market final period) and `SEBI_XIRR` (annual-effective XIRR on ACT/365, discounting on **scheduled due dates**, per SEBI's May-2025 RFQ circular) |
| Analytics | clean/dirty/accrued, YTM, Macaulay & modified duration, convexity, DV01, yield elasticity, **Z-spread** over a zero curve |
| Price elasticity of demand | constant-elasticity demand fitted on RFQ prints relative to engine fair value (OLS + bootstrap CI) → size-adjusted clearing price |
| Market-data hygiene | every quote yields exactly one row; unknown bonds, bad dates, NaN/negative prices, expired bonds, fat-finger yields (outside −5%…50%) are rejected with a reason code, never crash the run |

## Architecture (execution flow)

```
termsheets.json ─┐                         ┌─> scalar evaluate  (single RFQ, ~4 µs price / ~46 µs yield)
calendars/*.json ┼─> Bond (validated) ─> compile(settlement) ─> Kernel{cf[], e[], m, simple, accrued}
quotes.csv ──────┘        │                         └─> KernelBatch (width-bucketed) ─> vector evaluate
                          └─> build_schedule: due date + adjusted pay date per flow     (3.5M prices/s, 320k yields/s)
                                                      reference.py (Decimal-50) ─── parity oracle in tests/bench
```

**Compile once, evaluate many.** All convention logic (day counts, stubs, holidays,
amortization, SEBI vs street) lives in the compiler. Every bond then reduces to

    dirty(y) = Σ cf_k · (1 + y/m)^(−e_k)      (or Σ cf_k / (1 + y/m·e_k) for the money-market final period)

so the hot path is branch-free arithmetic that vectorizes across bonds. The yield solver is a
**safeguarded Newton** (Newton inside a shrinking bracket, bisection fallback): price is strictly
decreasing and convex in yield for positive cash flows, so the root is unique and convergence is
guaranteed for any feasible price.

```
src/bondengine/
  daycount.py   calendar.py   termsheet.py      conventions, rolls, schedule generation
  pricing.py                                    compiler + scalar kernel, solver, analytics
  batch.py                                      vectorized engine (power-of-two width buckets)
  reference.py                                  independent 50-digit Decimal/Fraction pricer
  curve.py      elasticity.py                   Z-spread; price elasticity of demand
  marketdata.py synthetic.py   benchmark.py     pipeline, seeded stress universe, metrics
  htmlreport.py __main__.py                     HTML report, CLI
tests/                                          unit, golden (Excel/ISDA/SEBI), property-based invariants
data/                                           sample term sheets, quotes (incl. 7 adversarial rows), curve, calendar
```

## Units and conventions to know

* Prices, accrued and DV01 are **per 100 of original face**. An amortizing bond with 75% outstanding
  therefore trades around 75, not 100.
* Yields are decimals (`0.0718` = 7.18%) in the bond's own convention (`yield_convention`).
* The sample holiday calendar contains only fixed-date national holidays and is illustrative;
  production would load the official exchange / FIMMDA list. The sample curve is illustrative too.

See `SUBMISSION.md` for the technical write-up.
