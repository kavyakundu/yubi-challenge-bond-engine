**Submission Header:** Problem 1 – High-Precision Bond Pricing Engine
**Candidate Name:** Kavya Kundu
**Institution & Roll Identifier:** VIT | 23BCE0027
**GitHub Repository Link:** https://github.com/kavyakundu/yubi-challenge-bond-engine
**Target Commit Hash:** a015ee53ddfb9e4fc49c526fcb596b23562054d6

## 1. Problem Definition
Price bonds deterministically and fast across real conventions (day counts, stubs, calendars, ex-coupon, amortisation) from noisy data. The hard part is *trust*: a fast pricer silently wrong is worse than a slow one.

## 2. Solution Approach
1. Load term sheets (TOML presets, e.g. `IN_GSEC`), quotes, curve.
2. Bad quotes are refused with typed reasons.
3. Each bond gets clean/dirty/accrued, yield, XIRR, Z-spread, durations, convexity, DV01, elasticity **plus a proven error bound, yield bracket and a hash-chained replayable receipt**.
4. Curve risk per par quote; P&L explained by Shapley attribution.

**Trade-off:** two arithmetic paths. Exact/interval arithmetic is too slow to serve; floats alone are unverifiable. So conventions compile once exactly, serve in float64, and are *certified* by intervals.

## 3. User Interface
CLI (`demo | run | price | fuzz | bench | generate`) plus a dependency-free `report.html`: curve, quote sensitivities, price/yield curve, cash flows, Shapley-vs-waterfall table, rejects, timings.

## 4. Architecture & Technical Approach
**Formulation.** Every yield-type quantity is one kernel, P(x) = Σ Aᵢ·e^{−Eᵢx}: street yield (x = ln(1+y/f)), XIRR (x = ln(1+y)), Z-spread (x = s, Aᵢ pre-discounted). `compile` is the only code that interprets conventions; it emits exact rationals Aᵢ, Eᵢ.

**Fast path.** Ragged length-sorted slot-major arrays, Knuth TwoSum summation in fixed order → *batch-invariant*: bit-identical alone, in any batch, or scalar. Yield solve: Newton on log P(x), which is convex and decreasing (log-sum-exp), started provably left of the root by Jensen's inequality → monotone convergence, no bracketing or tolerance knob.

**Proof path.** 128-bit interval arithmetic encloses the true price; yield brackets are proven by sign tests.

**Risk.** Reverse-mode node deltas; par-quote deltas via the implicit-function theorem (one adjoint solve per portfolio). **Explain.** Exact Shapley over {time, curve buckets, spread}; efficiency holds exactly. **Audit.** `verify` replays receipts bit-for-bit, falling back to the machine-independent proof across CPUs.

## 5. Invariants & Edge Conditions
Tested (131 cases; Hypothesis 150 or 2,000 examples each): QuantLib parity (price, accrued, yield, duration; all conventions, stubs, ex-coupon); ISDA reference values; price decreasing/convex; round trip; Σprincipal = face exactly; par-at-par; strip reconstitution (no arbitrage); certified error < 1e-13 in every yield regime; batch invariance; adjoint = finite differences; exact Shapley efficiency; byte-identical reruns.
Adversarial: every reject class, 1e±300/NaN targets, arbitrage curves (clean `BootstrapError`), settlement on maturity or before a coupon, out-of-sample seeds, and an **evolutionary fuzzer** breeding term sheets toward violations (15-min campaign: 6,048 term sheets, 1 crash found → fixed and pinned; worst proven error 2.7e-13 relative vs 1e-12 budget).

## 6. Benchmarks
| Workload | Result |
|---|---|
| Batch price, 100k / 1M bonds | 18 ms (5.4M/s) / 309 ms (3.2M/s) |
| Batch yield solve, 100k / 1M | 158 ms (634k/s) / 3.2 s; 4.25 Newton iterations avg; round-trip error ≤ 2.3e-15 |
| Single-bond risk, hot / cold (incl. compile) | p50 17 µs, p99 43 µs / p50 347 µs |
| Proven fast-path error | ≤ 2.2e-16 rel (benchmark); ≤ 3.9e-14 abs over the 2,000-bond market |
| Yield certificates | 1,703 / 1,703 proven; max bracket 6.1e-14 |
| Par-quote deltas, 3,000 bonds × 10 quotes | adjoint 53 ms vs bump 711 ms (13×); diff 2.9e-7 (FD truncation) |
| End-to-end demo | 16 s; 2,000/2,000 receipts replay bit-identically |

Environment: Python 3.14.6, NumPy 2.5.5, Intel x86-64, 8 logical CPUs, single-threaded, Windows 11. Data: seeded synthetic market (seed 7): 2,000 G-Sec/SDL/corporate/T-bill/UST/Eurobond term sheets, 5% corrupted quotes.

## 7. Trade-offs & Scalability
* Exact compile (~2,100 bonds/s) vs float serving: compile once per (bond, settle date), then serve millions/s.
* Certification (~0.9 ms/bond) runs asynchronously on every published price, or sampled in the hot path.
* Determinism forgoes multithreaded reductions; we parallelise *across* bonds.
* **At 10×:** bottlenecks are Python compile, certification, and memory (1M bonds ≈ 1 GB of flows; the solve turns memory-bound, hence 3.2 s not 1.6 s). Remedy: shard by bond id across processes (batch invariance makes shards exactly reproducible), cache compiled programs by (term-sheet hash, settle date), and port compile to Rust.

## 8. AI Assistance Audit Log
Claude (Anthropic, via Claude Code) wrote most code under my direction; QuantLib and interval arithmetic were independent oracles. Full log: `notes/ai_audit_log.md`. AI-introduced flaws:
1. **Off-by-one dropped every bond's principal**; batch paths agreed bit-for-bit (shared bug). Caught only by the independent scalar path.
2. **First-period exponent** f·yf(settle, next) is wrong for 30/360 (non-additive); the standard is DSC = E − A. Caught by the 2,000-example QuantLib run, not the 150-example CI run.
3. **Solver "no failure modes" claim** was false (overflow at 1e300, crawl at 1e-300); fixed by Newton in log space.
4. **Recursive ICMA stub walk** crashed on a 995-year bond the fuzzer evolved; made iterative.
