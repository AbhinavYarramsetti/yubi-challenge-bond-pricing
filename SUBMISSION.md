**Submission Header:** Problem 1 – High-Precision Bond Pricing Engine

**Candidate Name:** Abhinav Yarramsetti

**Institution & Roll Identifier:** Vellore Institute of Technology Chennai | 23BCE1816

**GitHub Repository Link:** https://github.com/AbhinavYarramsetti/yubi-challenge-bond-pricing

**Target Commit Hash:** c51a95e8c609df70e7fe708a1368462f2b9e7ccc (code freeze; later commits only edit SUBMISSION.md)

## 1. Problem Definition
Given the term sheet + price/yield, it should be possible to produce accurate, replicable prices, yield, and risk with sufficient scale. But all is not easy. Conventions are a big challenge. These include the calculation of day counts, stubs, holidays, amortization and the Indian rules (SEBI Actual/Actual with 366-day leap coupon year, with RFQ due date discounting).

## 2. Solution Approach
1. Term sheets are imported and become valid `Bond`s objects or otherwise rejected with explanations.
2. For each quote, the bond is compiled at settlement to a cash-flow kernel.
3. The kernel yields price↔yield, accrued, duration, convexity, DV01, Z-spread.
4. One row per quote: `OK` or `REJECTED` + reason code.
5. RFQ history can be used to produce a size-adjusted clearing price via a demand model.

**Trade-offs:** `float64` for speed and the use of the 50-digit `decimal` oracle to prove the precision stays below a certain threshold (about 1e-9). Decimal is about 470 times slower per price than `float64`. NumPy is used over C++ because of reproducibility and auditability (about 16x speed gain vs scalar).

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
  is ~2 min per settlement date. Fix: kernels depend only on (bond, settlement date), so we cache these per business day, recompiling only when we add a new bond or update a bond; shard compilation across processes (it is embarrassingly parallel); and vectorize schedule generation over `numpy.datetime64`.
* Next limit: N×K float64 memory; stream buckets in chunks.

## 8. AI Assistance Audit Log
**Tools:** Claude (Anthropic, Claude Opus 5.5) for code, tests and docs; verified against Excel, ISDA/SEBI examples and property tests.
**Flaws caught and fixed:**
1. **SEBI leap year.** The initial solution applied 366 to the period where 29 Feb occurred, if it happened to fall in the year ending on the period end. Therefore, the first part of the leap coupon year received a 365 value, which goes against the SEBI 2016 directive. It was discovered by a golden test, and the error was rectified by fixing the reference points to the coupon years (the anniversary of maturities).
2. **Batch path slower than scalar.** By padding to the maximum of the global 360 flow the throughput rose from 38k prices/s to 338k/s, and by width bucketing, it reached between 3.5–5.4M/s.
3. **Wrong invariant.** Proposed a test bounding the Macaulay duration by ACT/365 time. Hypothesized the counterexample: duration lives in the convention time unit of periods/m (the convention's own unit). Fixed the test, rather than the engine.
4. **Missing guard.** A 0.0001 price "solved" to an effective yield increase of 744%. Added a plausibility band.
