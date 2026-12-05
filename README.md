# bondengine: a bond pricer whose numbers you can check

Yubi Engineering Campus Challenge, **Problem 1: High-Precision Bond Pricing Engine**.

Most pricing engines give you a number. This one gives you a number together with:

- **a proof of how accurate it is.** Every price comes with an error bound computed by interval
  arithmetic. Every implied yield comes with a proven bracket that contains the exact yield.
- **an explanation of where it came from.** Sensitivities are computed exactly by reverse mode, and
  price moves are broken down by exact Shapley attribution.
- **evidence that it was attacked.** An evolutionary fuzzer searches for term sheets that break the
  invariants, and an independent check runs against QuantLib.
- **an audit trail.** Every published price gets a hash-chained receipt holding everything needed to
  reproduce it. `bondengine verify` replays the log and detects any edit, deletion or reordering.

## One command

```bash
make run
```

This builds a pinned image and runs the full demo: sample market → validation → batch pricing →
certification → explanation → fuzzer → benchmarks. The report lands in `out/`. It runs in about 30 s
after the image build.

Without `make`:

```bash
docker build -t yubi-bond-engine:1.0.0 .
mkdir -p out && docker run --rm --user "$(id -u):$(id -g)" -v "$PWD/out:/app/out" yubi-bond-engine:1.0.0 demo
```

Other targets: `make test` runs the full invariant suite in the container. `make test-thorough` runs
2,000 Hypothesis examples per property. `make fuzz` and `make bench` run the fuzzer and benchmarks.
`make local-setup local-run local-test` does the same without Docker on Python 3.12+.

**Outputs:**
- `out/report.html`: self-contained visual report
- `out/results.csv`: per-bond clean, dirty, accrued, yield, XIRR, Z-spread, durations, convexity,
  DV01, elasticity, and the certified error and yield bracket
- `out/rejects.csv`: every refused quote, with a reason code
- `out/summary.json`
- `out/receipts.jsonl`: one hash-chained, self-contained receipt per price (replay with
  `verify out/receipts.jsonl`)
- `out/hall_of_shame.json`: the nastiest term sheets the fuzzer found
- `out/bench.json`

### Bring your own data (out-of-sample)

```bash
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD/mydata:/app/mydata" -v "$PWD/out:/app/out" yubi-bond-engine:1.0.0 \
    run --data mydata --as-of 2026-12-04T16:00:00
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD/out:/app/out" yubi-bond-engine:1.0.0 generate --seed 42 --out out/m42  # fresh synthetic market
docker run --rm yubi-bond-engine:1.0.0 price --bonds data/sample/bonds.toml --id GSEC00002 --settle 2026-12-07 --clean 101.25
```

**Input formats:**
- `bonds.toml`: one `[[bond]]` table per term sheet. `preset` fills market defaults, and any field can
  override them.
- `quotes.csv`: columns `bond_id,timestamp,kind,value`, with `kind` either `clean` or `yield`.
  Yields are in %.
- `curve.csv`: columns `tenor_years,par_yield_pct`.

```toml
[[bond]]
id = "GS2034"
preset = "IN_GSEC"          # semi-annual, 30/360, IN calendar, T+1
issue = 2024-06-17
maturity = 2034-06-17
coupon = "7.10"             # percent, parsed as an exact decimal
# any preset field can be overridden: frequency, daycount, stub, eom, ex_coupon_days,
# settlement_days, calendar, bdc, first_coupon, redemption, amortization = [{date=..., percent="20"}]
```

**Presets:**

| Preset | Market |
|---|---|
| `IN_GSEC` | Indian government securities |
| `IN_SDL` | Indian state development loans |
| `IN_CORP` | Indian corporate bonds |
| `IN_TBILL` | Indian treasury bills |
| `US_TREASURY` | US Treasuries |
| `EUROBOND` | Eurobonds |

**Day counts:**
- ACT/365F
- ACT/360
- ACT/ACT-ISDA
- ACT/ACT-ICMA (with notional periods for stubs)
- 30/360 Bond Basis
- 30E/360

**Schedules:**
- Frequencies 0 (zero coupon), 1, 2, 3, 4, 6 and 12
- Short or long first and final stubs
- End-of-month rule
- Business-day calendars loaded from TOML
- Ex-coupon windows (negative accrued)
- Amortisation

## Architecture: execution flow

```
 bonds.toml ──► instruments ──► schedule ──► cash-flow program (exact Fractions)
                    │  presets      │ anchored dates, stubs, EOM, calendars
 quotes.csv ──► marketdata.validate ── typed rejects (MALFORMED, STALE, FUTURE, ...)
                    │
                    ▼
            compile(bond, settle, measure)   ← the ONLY place conventions are interpreted
                    │      P(x) = Σ A_i · exp(−E_i · x)   (A_i, E_i exact rationals)
          ┌─────────┴───────────────┬─────────────────────────┐
          ▼                         ▼                         ▼
   kernel.Book (fast)        certify (proof)            curve.CurveBook
   float64, ragged SIMD      128-bit interval           bootstrap, Z-spread (same kernel, x = s)
   TwoSum summation          arithmetic: proves         reverse-mode node deltas,
   log-space Newton          |fast − exact| ≤ ε         par-quote deltas via implicit-function
   batch-invariant           and y* ∈ [y_lo, y_hi]      theorem (one adjoint solve)
          │                         │                         │
          └──────────────┬──────────┴─────────────────────────┘
                         ▼
          engine.run_pipeline ──► explain (exact Shapley P&L) ──► report.html / CSV / JSON
                         ▲
          fuzz: evolves term sheets toward invariant violations ──► hall_of_shame.json
```

The design idea is that every yield-type question reduces to the same function. Street yield, XIRR
(effective annual yield on actual payment dates) and Z-spread over a curve differ only in how the
cash flows are *compiled*:

- street yield: x = log(1+y/f)
- XIRR: x = log(1+y)
- Z-spread: x = s, with amounts pre-discounted on the curve

So one carefully engineered kernel (fast, compensated, provably convergent, certified) serves all of
them.

| Module | Responsibility |
|---|---|
| `daycount.py` | Six conventions, exact `Fraction` year fractions, ICMA notional periods |
| `calendars.py`, `schedule.py` | Business days and roll conventions; anchored schedule generation with stubs and EOM |
| `instruments.py` | TOML term sheets and presets → immutable `Bond` → exact cash flows (amortisation, redemption) |
| `compile.py` | (bond, settlement date, measure) → exponential-sum kernel; accrued interest, ex-coupon |
| `kernel.py` | Fast path: batch pricing, analytic risk, globally convergent yield solver |
| `certify.py` | Proof path: interval enclosures, price certificates, yield certificates |
| `curve.py` | Bootstrap; Z-spread; adjoint node and par-quote sensitivities |
| `explain.py` | Exact Shapley P&L attribution (compared with order-dependent waterfalls) |
| `elasticity.py` | Price/yield elasticity, plus a logistic demand model with an optimal-markup quote |
| `marketdata.py` | Exact-decimal quote parsing, typed rejection |
| `fuzz.py` | Evolutionary adversarial search |
| `receipts.py` | Hash-chained pricing receipts; replay verification with a machine-independent fallback via the proof path |
| `bench.py`, `report.py`, `engine.py`, `cli.py` | Benchmarks, HTML report, pipeline, CLI |

## Tests (`tests/`, 131 cases; 150 Hypothesis examples per property in CI, 2,000 with `thorough`)

- **Parity with QuantLib 1.44** (an implementation we did not write): clean price, accrued, yield
  and modified duration on random bonds across all day counts, frequencies 1–12, stubs, EOM and
  ex-coupon. Also day-count fractions on random date pairs.
- **Reference values:** the ISDA ACT/ACT worked examples, and 30/360 versus 30E/360 discriminating
  cases.
- **Invariants:**
  - price strictly decreasing and convex in yield
  - yield → price → yield round trip
  - principal sums to face (exact)
  - accrued interest bounded by the current coupon
  - a par bond prices at exactly 100 on a coupon date
  - zero-coupon closed form
  - strip/reconstitution (no arbitrage)
  - Shapley efficiency is *exact*, null-player factors get *exactly* 0, and Shapley is
    order-independent
- **Proof path:** the fast price stays within its certified bound in every yield regime. Yield
  certificates are proven on every round trip.
- **Batch invariance:** a bond's price is bit-identical alone, in any batch, at any position, and on
  the scalar path.
- **Adjoint sensitivities** match central finite differences, both for zero nodes and for par quotes
  through a full re-bootstrap.
- **Adversarial inputs:**
  - every quote-rejection class
  - infeasible price targets (1e-300, 1e300, NaN, negative)
  - arbitrage-implying curves, which give a clean `BootstrapError`
  - settlement before issue, on maturity, or one day before a coupon
  - an out-of-sample market for 3 extra seeds
  - determinism: identical bytes across runs
- **Receipts:** bit-identical replay; edited, deleted, reordered and re-signed forgeries are caught;
  a simulated last-bit difference from another machine is accepted through the proof, not bit
  equality.
- **CI:** `.github/workflows/ci.yml` runs the suite from the hash lock, a thorough property run, and
  `make run` inside the container with a 3-minute assertion.
- **Regressions** (`test_regressions.py`): every bug that property tests or the fuzzer found is
  pinned here. See `notes/ai_audit_log.md`.

See `SUBMISSION.md` for the technical write-up and benchmark numbers.
