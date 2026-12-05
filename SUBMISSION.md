**Submission Header:** Problem 1 – High-Precision Bond Pricing Engine
**Candidate Name:** [FULL NAME]
**Institution & Roll Identifier:** VIT | [ROLL NUMBER]
**GitHub Repository Link:** [URL]
**Target Commit Hash:** [SHA]

## 1. Problem Definition
Price fixed-income instruments deterministically and fast, across real term-sheet conventions (day counts, stubs, calendars, ex-coupon, amortisation), from noisy market data. The hard part is *trust*: a pricer that is fast but silently wrong by a convention or a rounding error is worse than slow.

## 2. Solution Approach
1. A desk loads term sheets (TOML + market presets, e.g. `IN_GSEC`), quotes and a par curve.
2. Bad quotes are refused with typed reasons, never priced.
3. Every bond gets clean/dirty/accrued, street yield, XIRR, Z-spread, duration, convexity, DV01, elasticity — **plus a proven error bound and a proven yield bracket**.
4. Curve risk is reported per par quote; P&L moves are explained by exact Shapley attribution.

**Trade-off:** two arithmetic paths instead of one. Exact rationals + 128-bit interval arithmetic are too slow to serve; floats alone are unverifiable. So conventions are compiled once in exact arithmetic, served in float64, and *certified* by intervals.

## 3. User Interface
CLI (`demo | run | price | fuzz | bench | generate`) and a dependency-free `report.html`: curve, per-quote sensitivities, price/yield with duration tangent, cash-flow program, Shapley-vs-waterfall table, rejects, stage timings.

## 4. Architecture & Technical Approach
**Formulation.** Every yield-type quantity reduces to one kernel, P(x) = Σ Aᵢ·e^{−Eᵢx}: street yield (x = ln(1+y/f)), XIRR (x = ln(1+y)), Z-spread (x = s, Aᵢ pre-discounted). `compile` is the only code that interprets conventions; it emits exact rationals Aᵢ, Eᵢ.

**Fast path.** Ragged length-sorted slot-major arrays (zero work on padding), Knuth TwoSum compensated summation in fixed order → *batch-invariant*: bit-identical alone, in any batch, or on the scalar path. Yield solve: Newton on log P(x), which is convex and decreasing (log-sum-exp), started provably left of the root by Jensen's inequality → monotone convergence, no bracketing or tolerance knob.

**Proof path.** mpmath interval arithmetic encloses the true price; a yield bracket is proven by sign-testing P at both ends.

**Risk.** Reverse-mode node deltas; par-quote deltas through the bootstrap via the implicit-function theorem (one adjoint solve per portfolio). **Explain.** Exact Shapley over {time, curve buckets, spread}, accumulated in `Fraction` so efficiency holds exactly.

## 5. Invariants & Edge Conditions
Guaranteed and tested (114 cases; Hypothesis 150/2,000 examples): QuantLib parity (price, accrued, yield, duration; all day counts, freq 1–12, stubs, EOM, ex-coupon); ISDA reference values; price strictly decreasing/convex; round trip; Σprincipal = face exactly; accrued ≤ coupon; par-at-par; strip-reconstitution (no arbitrage); certified error < 1e-13 relative in every yield regime; batch invariance; adjoint = finite differences; Shapley efficiency/null-player exact; byte-identical reruns.
Adversarial: every reject class, 1e±300/NaN targets, arbitrage curves (clean `BootstrapError`), settlement on maturity / day before coupon, zero remaining period under 30/360, out-of-sample seeds, plus an **evolutionary fuzzer** that breeds term sheets toward invariant violations ([FUZZ_STATS]).

## 6. Benchmarks
[BENCH_TABLE]

## 7. Trade-offs & Scalability
* Exact compile (~[COMPILE] bonds/s) vs float serving: compile once per (bond, settle date), cache, serve millions/s.
* Certification costs ~[CERT] ms/bond: run on every published price asynchronously, or on a sample in the hot path.
* Bit-for-bit determinism forgoes multithreaded reductions; we parallelise *across* bonds instead.
* **At 10×:** bottlenecks are (1) Python-level compile and (2) certification. Remedy: shard by bond id across processes (embarrassingly parallel, batch invariance makes shards exactly reproducible), cache compiled programs keyed by (term-sheet hash, settle date), and move compile into Rust/Cython; the kernel is already memory-bound and would move to float64 SIMD in native code unchanged.

## 8. AI Assistance Audit Log
Claude (Anthropic) via Claude Code wrote most code under my direction; QuantLib and interval arithmetic were the independent oracles. Full log: `notes/ai_audit_log.md`. Flaws it introduced:
1. **Off-by-one dropped every bond's principal**; the batch and one-bond paths agreed bit-for-bit (shared bug). Caught only because the scalar path was independent.
2. **First-period exponent** f·yf(settle, next) is wrong for 30/360 (non-additive); the standard is DSC = E − A. Caught by the 2,000-example QuantLib run, not the 150-example CI run.
3. **Solver "no failure modes" claim** was false (overflow at 1e300, crawl at 1e-300); fixed by Newton in log space.
