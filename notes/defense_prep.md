# Defense prep: likely questions and answers

Each answer lists the file to show if they ask you to open the code.

## The 60-second pitch
"Every price my engine publishes comes with a proof of its accuracy.

- **Conventions** are compiled once, in exact rational arithmetic, into one kernel:
  P(x) = Σ A·e^(−E·x). Street yield, XIRR and Z-spread are all this same kernel.
- **The fast path** is float64. It's vectorised, batch-invariant, and uses a Newton solver that
  provably converges.
- **The proof path** uses interval arithmetic to bound the fast path's error, typically to about
  1e-15 relative.
- **Checks:** QuantLib is the independent oracle, and an evolutionary fuzzer attacks the invariants.
- **Risk and explanation:** sensitivities are exact (adjoint, through the bootstrap), and P&L moves
  are explained with exact Shapley values, which is the same maths as SHAP in ML explainability."

## Correctness

**Q: How do you know your prices are right?**

There are two separate questions, answered by two separate checks:
1. *Right conventions?* We compare against QuantLib, an implementation we didn't write: price,
   accrued, yield and duration agree to 1e-9 on thousands of random bonds. We also check the
   ISDA worked examples (`tests/test_quantlib_parity.py`, `tests/test_daycount.py`).
2. *Right arithmetic?* Interval arithmetic proves |fast − exact| ≤ bound for every bond
   (`certify.py`). On the sample run the max proven error is about 4e-14 on a price near 100.

**Q: QuantLib differs from you by ~1e-13. Who's right?**

We are, provably. Our certified bound is about 7e-15, so the true value is within 7e-15 of our
number. The extra gap is QuantLib's own floating-point accumulation. For day-count fractions we
return the exact rational, rounded once.

**Q: Did you ever disagree with QuantLib on substance?**

Yes, for a single-period irregular ACT/ACT-ICMA bond. QuantLib's schedule-based ISMA mode gives
200/532, while ICMA Rule 251 gives 200/366, using the notional annual period. We follow ICMA, and
the case is pinned in `test_regressions.py`. QuantLib's classic ISMA mode agrees with us.

**Q: What's E − A?**

In the first, partial period, the remaining fraction is "full period minus accrued", not
"settlement to next coupon". Under 30/360 these differ, because the convention isn't additive:
Jan 31 → Jan 15 is 345 days, but Jan 15 → Jan 31 is 16. This was an AI-introduced bug that the
2,000-example test run caught.

**Q: Ex-coupon?**

The record date is the coupon date minus `ex_coupon_days`. A trade settling after the record date
doesn't receive the coupon and carries negative accrued (the days from settlement to the coupon).
Settling on the coupon date itself is not ex-coupon. Parity with QuantLib is tested.

**Q: Why exact `Fraction`s, and isn't that slow?**

Day-count fractions are ratios of integers by definition, so rounding them is a choice, not a
necessity. Compile runs once per (bond, settlement date), at a few thousand bonds per second. The
hot path is float64.

## The solver

**Q: How does your yield solver avoid failing?**

1. Substitute x = log(1 + y/f). Then P(x) = Σ A·e^(−E·x), with A ≥ 0 and E ≥ 0.
2. log P(x) is a log-sum-exp of affine functions, so it is convex and strictly decreasing.
3. Newton on a convex decreasing function, started to the left of the root, climbs monotonically
   with no overshoot.
4. The start comes from Jensen's inequality: P(x) ≥ S·e^(−Ē·x), where S = ΣA and Ē is the
   A-weighted mean of E. Solving that bound equal to the target gives x₀ ≤ root, provably.
5. It stops at the float fixed point, when an iterate no longer increases. There is no tolerance
   knob. Typically 4–6 iterations.

See `kernel.py::solve_x`.

**Q: Why Newton on log P, not on P?**

Newton on P crawls when the root is far away (about 1/E per step) and overflows for extreme
targets. On log P a single cash flow is solved in exactly one step. Found by
`test_infeasible_targets` (audit incident 2).

**Q: What if there's no solution?**

The target is rejected, never silently clamped:
- a non-finite or non-positive target is infeasible
- if the Jensen start is beyond the domain cap, infeasibility is proven
- if the price is not representable along the Newton path, the row is infeasible

The engine reports these as `IMPLAUSIBLE_PRICE`.

## Performance

**Q: Where does the speed come from?**

- **Layout.** Bonds are stored as columns sorted by number of cash flows. Slot k only touches the
  contiguous prefix of bonds that still have a k-th flow, so no work is spent on padding.
- **Kernel.** Each step is a few numpy ufuncs across all bonds, with buffers reused in place.
- **Solver.** It compacts to the still-active rows once fewer than half remain.

**Q: What is batch invariance, and why care?**

A bond's price is bit-identical whether it is priced alone, in a batch of a million, or at any
position in the batch. It is also identical on the scalar path. Two reasons this matters:
- Results are reproducible regardless of how you shard or batch (audit and regulatory requirements).
- It's a strong test oracle. It caught audit incident 1: the scalar path disagreed with the batch.

It works because compensated (TwoSum) summation runs in a fixed slot order, per bond.

**Q: Single-bond latency?**

The scalar path replays the same IEEE operations in plain Python floats, so it is bit-identical to
the batch path at much lower latency. See `bench.json`.

**Q: At 10× scale?**

The bottlenecks are Python-level compile and certification.
- Shard by bond id across processes. Batch invariance makes the shards exactly reproducible.
- Cache compiled programs keyed by (term-sheet hash, settlement date).
- Certify asynchronously, off the hot path.
- Move compile to Rust/Cython. The kernel is memory-bound and ports directly.

## Risk and explainability

**Q: How do you get sensitivities to par quotes without bumping?**

The curve z is defined implicitly by the bootstrap residuals G(z, q) = 0. By the implicit-function
theorem, dz/dq = −J_z⁻¹·J_q, so dP/dq = −(J_z⁻ᵀ·∇_z P)ᵀ·J_q. That is one linear solve for the
whole portfolio. It's exact (independent of how tightly the bootstrap converged), verified against
central finite differences with a full re-bootstrap, and 13–40× faster than bumping (the gap grows with the number of quotes)
(`curve.py::quote_deltas`).

**Q: Why Shapley for P&L?**

A waterfall attribution depends on the order you apply the factors in: interaction terms land on
whichever factor goes second. The report shows the "time" factor changing between the time-first
and time-last orders. Shapley values are the unique attribution that is efficient, symmetric, gives
zero to null factors and is additive. It's the same idea as SHAP in ML explainability, which ties
to my XAI work. With 5 factors that's 32 exact revaluations, with no sampling. Values are
accumulated in `Fraction`, so they sum to the total *exactly*.

**Q: "Price elasticity of demand"?**

Two readings, both implemented:
1. Price/yield elasticity, (dP/P)/(dy/y) = −D_mod·y, reported per bond.
2. The marketplace reading: fill probability versus dealer markup. It's a logistic model fitted by
   maximum likelihood from RFQ logs. The quote that maximises expected revenue satisfies the Lerner
   condition, elasticity = −1, and that's a tested invariant (`elasticity.py`).

## Engineering

**Q: How is the build reproducible?**

- The base image is pinned by tag *and* multi-arch digest.
- Every dependency is installed from hash-locked files with `--require-hashes --no-deps`.
- I checked that Linux wheels exist for both amd64 and arm64.
- `PYTHONHASHSEED=0`.
- Hypothesis is derandomised in CI.
- Byte-identical output across runs is a test.

**Q: What would you do with more time?**

- Pricing receipts: hash the inputs, conventions and engine version for every price, with a
  `verify` command and replay of an event-sourced market log.
- Incremental re-pricing on a dependency DAG, so a quote tick re-prices only the bonds it affects.
- Callable and floating-rate bonds. The compile layer already isolates conventions, so these are
  new compilers feeding the same kernel.
- A native (Rust) compile step.

## Receipts and audit

**Q: How would an auditor check a price you published last week?**

Every price has a receipt in `receipts.jsonl`. It holds the full canonical term sheet, including the
calendar definition, plus the settlement date, the exact quote, the engine version, and the outputs
as exact float hex. Run `bondengine verify` and it recomputes every receipt.

**Q: What stops someone editing the log?**

The receipts form a SHA-256 hash chain: each receipt embeds the previous one's hash.
- An edit, a deletion or a reordering breaks the chain.
- A forger who re-signs the whole chain is still caught, because the numbers are recomputed from
  the inputs.

**Q: Floats differ across CPUs. Won't replay fail on another machine?**

If the replay isn't bit-identical, verification falls back to the interval-arithmetic proof. That
proof uses pure integer and mpmath arithmetic, so it gives the same answer on every machine. The
receipt passes only if its published price lies within its published, proven error bound of the
exact price. All of this is tested, including a simulated last-bit difference.

**Q: Did building receipts find anything?**

Yes. Replay was bit-identical for only 1,648 of 2,000 prices on the *same* machine. The pipeline
built the solve target as `float(quote) + float(accrued)` (two roundings) while replay used
`float(quote + accrued)` (one rounding). We switched the pipeline to the exact form, and now
2,000/2,000 replay bit-identically.

## Live "modified constraint" drills

Practise these before the session:
- **"Make GS2034 quarterly with a long first stub."** Edit the TOML (`frequency = 4`,
  `stub = "long_first"`), then run `price`. No code change.
- **"Add a holiday."** Add a calendar TOML with `holidays = [...]` and load it with
  `load_calendar`.
- **"Yield on a different basis."** Use `--measure xirr`, or compile with `Measure.XIRR`.
- **"New day count."** Add an enum entry and a branch in `daycount.year_fraction`, add a QuantLib
  parity entry, and every invariant test runs on it automatically.

## Numbers to have at your fingertips (from `out/bench_full/bench.json` and the demo)

| Measure | Value |
|---|---|
| Batch pricing | 5.4M bonds/s at 100k; 3.2M/s at 1M |
| Yield solve | 634k bonds/s; 4.25 Newton iterations on average, max 6 |
| Single-bond risk latency | p50 17 µs (hot path), 347 µs including compile |
| Max proven price error, 2,000-bond market | 3.9e-14 absolute |
| Max proven yield bracket | 6.1e-14 |
| Certified yields | 1,703 / 1,703 |
| Tests | 131, with 150 Hypothesis examples per property in CI and 2,000 in `thorough` mode |
| Fuzz campaign | 15 minutes, 6,048 term sheets, 1 crash found and fixed |
| Demo end to end | 16 s |
