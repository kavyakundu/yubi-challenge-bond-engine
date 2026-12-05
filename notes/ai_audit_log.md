# AI assistance audit log (running)

Tools: Claude (Anthropic, Claude Code agent) for code generation and review; QuantLib 1.44 and
mpmath interval arithmetic used as independent oracles to catch AI mistakes.

## Incident 1 — off-by-one in the ragged kernel layout (caught by the bit-identity check)

* **What the AI wrote.** Rewriting the batch kernel to a length-sorted ragged layout, the AI computed
  "how many bonds have a k-th cash flow" as `np.searchsorted(-ns, -k, side="left")`, which counts
  bonds with *more than* k flows instead of *at least* k.
* **Effect.** Every bond silently lost its final cash flow (the principal redemption). Prices fell
  by ~20%, yet the batch path and the one-bond batch path agreed *bit-for-bit*, because both used the
  same wrong slot counts. A self-consistency test alone would have passed.
* **How it was caught.** The scalar single-bond path is written independently (it reads the
  bond's flow count directly) and the invariant "scalar == batch, bitwise" failed: 115.39 vs 92.13.
* **Fix.** `side="right"` (count `ns >= k`). Regression: `tests/test_kernel.py::test_slot_counts_cover_every_flow`
  plus the QuantLib parity suite, which compares against an implementation we did not write.
* **Lesson.** Two code paths sharing a helper are not independent oracles. Invariants must
  compare against something computed a different way.

## Incident 2 — "no failure modes" claim on the Newton solver was false

* **What the AI claimed.** The first solver docstring asserted global convergence with "no failure
  modes beyond the domain clamp". Newton on P(x) is monotone, but *not fast* when the root is far:
  for a 322-flow monthly bond and a target of 1e-300 it crept ~1/E per step and hit the iteration
  cap; for a target of 1e300 the price overflowed to inf and the solver returned a bogus "root".
* **Caught by.** `test_infeasible_targets` (hand-written adversarial targets).
* **Fix.** Newton on log P(x) instead of P(x). log-sum-exp is still convex and decreasing, so the
  monotone no-overshoot argument and the Jensen left-start both survive, and a single exponential is
  solved in one step. Non-finite prices along the path mark the row infeasible; a Jensen start
  beyond the domain cap proves infeasibility immediately. Mean iterations dropped 4.6 -> 4.2.

## Incident 3 — first-period discount exponent: subtly wrong for 30/360

* **What the AI wrote.** Exponent of the first (fractional) period = f * yf(settle, next coupon).
* **Why it is wrong.** 30/360 is not additive: from Jan 31 to Jan 15 is 345 days but Jan 15 to
  Jan 31 is 16, so accrued + remaining != one period. The market-standard formula (SIFMA,
  "DSC = E - A") defines the remaining fraction as the full period minus the accrued part.
* **Caught by.** The 2,000-example Hypothesis run against QuantLib (the 150-example CI profile never
  generated a settlement date before a 31st): price 25.9557 vs 25.9718 on a 12-year 30/360 zero.
* **Fix.** `e0 = f * (yf(start, end) - yf(start, settle))`. Regression test pinned in
  `tests/test_regressions.py`.

## Incident 4 — recursive ICMA stub walk (found by the evolutionary fuzzer)

* **What the AI wrote.** The long-first-period branch of ACT/ACT-ICMA recursed once per notional
  reference period.
* **Found by.** The 15-minute fuzz campaign (seed 2026, 6,048 term sheets) evolved a zero-coupon
  ICMA bond with a ~995-year first period: `RecursionError`, i.e. a crash escaping the conventions
  layer, which the fuzzer classifies as an invariant violation.
* **Fix.** Iterative walk anchored at the reference start (mirrors the forward walk). Genome pinned
  in `tests/fuzz_regressions.json`; explicit case in `test_regressions.py`.

## Deliberate divergences from QuantLib (not bugs; documented and pinned)

1. **Single-period irregular ICMA bonds.** QuantLib's schedule-aware ISMA mode yields 200/532 for a
   200-day annual bond; ICMA Rule 251's notional annual period gives 200/366. We follow ICMA.
2. **Stub notional periods on clamped dates.** For maturity Aug 29 the regular grid is
   Feb 28 / Aug 29; we measure a short first stub against Aug 29 -> Feb 28 (the grid), QuantLib
   against Feb 28 - 6m = Aug 28.
3. **30/360 on reversed dates.** We define yf(b, a) = -yf(a, b); QuantLib applies the day rules to
   the reversed pair. Never reached in pricing.
4. **Last-ulp day-count differences.** We return the exact rational rounded once; QuantLib
   accumulates in floats.
