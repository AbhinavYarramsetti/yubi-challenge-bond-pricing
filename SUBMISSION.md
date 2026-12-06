**Submission Header:** Problem 1 – High-Precision Bond Pricing Engine
**Candidate Name:** Abhinav Yarramsetti
**Institution & Roll Identifier:** Vellore Institute of Technology Chennai | 23BCE1816
**GitHub Repository Link:** https://github.com/AbhinavYarramsetti/yubi-challenge-bond-pricing
**Target Commit Hash:** 400115bdb5f144dd1e27235ae7bf6c3d7769076f (code freeze; the following commit only fills in this line)

## 1. Problem Definition
Turn term sheet + quote (price or yield) into exact, reproducible prices, yields and risk at
marketplace scale. The hard part is conventions: day counts, stubs, holidays, amortization, and
Indian rules (SEBI Actual/Actual, 366-day leap coupon year, RFQ due-date discounting).

## 2. Solution Approach
1. Term sheets load as validated `Bond`s (invalid ones rejected with reasons).
2. Each quote **compiles** its bond at settlement into a cash-flow kernel.
3. The kernel yields price↔yield, accrued, duration, convexity, DV01, Z-spread.
4. One row per quote: `OK` or `REJECTED` + reason code.
5. A demand model converts RFQ history into a size-adjusted clearing price.

**Trade-offs:** float64 for speed, with a 50-digit `decimal` oracle that proves the error stays
under 1e-9 (Decimal measured ~470× slower per price); NumPy over C++ (reproducible, auditable; already ~16× scalar throughput).

## 3. User Interface
CLI (`make run`); `results.csv`/`report.json` for machines; `report.html` (blotter, per-bond price/yield curves, rejects, metrics) for humans.

## 4. System Architecture & Technical Approach
Every convention reduces to `dirty(y) = Σ cf_k (1+y/m)^(−e_k)`: STREET uses `e_k = k + DSC/E` at
coupon frequency, and SEBI_XIRR uses `e_k = days(due_k)/365` with m = 1. The convention logic lives
only in the compiler, so the hot path has no branches.
* **Yield solver:** price is strictly decreasing and convex in y, so the root is unique. A safeguarded
  Newton (bracket + bisection fallback) always converges and rejects infeasible prices explicitly.
* **Batch engine:** kernels in power-of-two width buckets; zero padding contributes exactly 0, so
  no masking. Per-row Newton with convergence masks.
* **Demand elasticity:** `ln Q = α + ε·ln(P/P_fair)`, OLS + bootstrap CI; the fair-price anchor
  keeps coupon/tenor effects out of ε.

## 5. Invariants, Concurrency & Edge Conditions
Tested by Hypothesis on random term sheets (~1,500 generated cases per run):
price↔yield round-trip; price strictly decreasing and convex; `dirty = clean + accrued`;
0 ≤ accrued ≤ period coupon; principal sums to par; schedules contiguous and strictly increasing;
duration ≤ horizon; analytic risk equals finite differences; float result within 1e-9 of the
50-digit reference; vector result equals scalar; **outputs bit-identical under row permutation**
(the batch is a pure function, so it is safe to shard or parallelize).
Golden values: Excel `PRICE` = 94.63436162 and `YIELD` = 6.5% (exact), ISDA ACT/ACT examples, the
SEBI 2016 leap-year example.
Edge cases: money-market final period, settlement one day before maturity, negative yields, ICMA
stubs, holiday maturities, amortization; NaN/zero/negative/1e12 prices, expired bonds, malformed
inputs, fat-finger yields.

## 6. Benchmarks (50,000 seeded synthetic bonds; Python 3.13.18, NumPy 2.5.3, 2 vCPU Xeon @ 2.3 GHz, single thread)
| Metric | Value |
|---|---|
| Vector price / yield throughput | 3.49M/s / 320k/s |
| Scalar price latency p50 / p99 | 3.7 µs / 12.5 µs |
| Scalar yield latency p50 / p99 | 46 µs / 168 µs |
| Max \|vector − scalar\| | 5.7e-14 per 100 |
| Max \|float − Decimal-50\| (300 bonds) | 1.3e-12 per 100 |
| Yield convergence | 100% |
| Demand ε (true −350) | −350.4, 95% CI [−352.0, −348.6] |

Universe regenerated from a seed each run: 7 day counts, 2 yield conventions, 0–12 coupons/yr, 4m–30y, amortizers.

## 7. Trade-Off Analysis & Scalability Limits
* Width bucketing caps padding at 2× per row. Global padding (to 360 flows) was 90× slower.
* **10× bottleneck: compiling term sheets** (≈4k bonds/s; pure Python dates). At 500k bonds that
  is ~2 min per settlement date. Fix: kernels depend only on (bond, settlement date), so cache
  them per business day and recompile only new or changed bonds; shard compilation across
  processes (it is embarrassingly parallel); vectorize schedule generation over
  `numpy.datetime64`.
* Next limit: N×K float64 memory; stream buckets in chunks.

## 8. AI Assistance Audit Log
**Tools:** Claude (Anthropic, Claude Opus 5.5) for code, tests and docs; verified against Excel, ISDA/SEBI examples and property tests.
**Flaws caught and fixed:**
1. **SEBI leap year.** The first version used 366 only when 29-Feb fell in the year *ending at*
   the period end. The first half of a leap coupon year therefore got 365, which contradicts the
   SEBI 2016 circular ("both half years"). Caught by a golden test. Fixed by anchoring to the
   coupon year (maturity anniversaries).
2. **Batch path slower than scalar.** Padding to the global 360-flow maximum gave 38k prices/s vs
   338k/s scalar. Width-bucketing raised it to ~3.5–5.4M/s.
3. **Wrong invariant.** A suggested test bounded Macaulay duration by ACT/365 time. Hypothesis
   found a counter-example: duration lives in the convention's own time unit (periods/m). Fixed
   the test, not the engine.
4. **Missing guard.** A 0.0001 price "solved" to a 744% yield. Added a plausibility band.
