# ADR 0001: arima-garch is the independent reference for the forecast platform's GARCH models, not its production engine

- Status: Accepted (G1, 2026-12-06)
- Date: 2026-12-06
- Related: [roadmap.md](../roadmap.md) (milestone VM-A0, the fixes this decision
  requires); fafnir's
  [forecasts master roadmap](https://github.com/rtrimble13/fafnir/blob/main/doc/plans/operation-fafnir-forecasts-master-roadmap.md)
  (decision Q1, milestone VM-A0, gate G2) and its
  [open-questions memo](https://github.com/rtrimble13/fafnir/blob/main/doc/plans/forecast-open-questions.md)
  (Phase 0, spikes S1 and S2, and "Q1 — reconfirmation", the evidence below);
  norn's ADR 0002 (the engine), drafted in fafnir under `doc/plans/norn/docs/adr/`
  until the norn repository exists; [project_review_20260617.md](../project_review_20260617.md)
  (the earlier review whose seven defects are closed)
- RV-IDs: RV10, RV11

## Context

**The forecast platform.** fafnir, the market-data warehouse, is being extended to
hold return and volatility estimates and forecasts ("Operation Fafnir — Forecasts").
A new Python package, **norn**, built on fu's pattern, computes them: realized
estimates, and volatility forecasts from EWMA, GARCH(1,1)-t, GJR(1,1)-skew-t and
HAR-RV, for about 5,300 series, with forecast origins from 2001 and a monthly refit
on a rolling window. Its outputs are loaded by fafnir and served through
`duk forecast`, and they feed backtests, capital market assumptions and portfolio
optimization. The project's rule, as in every repository it touches, is that a
silently wrong number is the worst failure.

**The question.** The project asked (its Q1) which software should estimate the
GARCH family. The options were arima-garch alone (all of the engine in C++),
arima-garch fixed and extended as the GARCH engine inside a Python engine with
Python's `arch` as test oracle (option B), extending fu, or a Python engine with
`arch` as the GARCH engine and arima-garch as an independent cross-check in CI
(option D′, a "reversed oracle"). The owner chose D′ on 2026-12-06, conditional on
two spikes, and reconfirmed it once they were in.

**What arima-garch is, at v1.3.0 (`493d6c9`).** A C++20 library and the `ag` CLI
for ARIMA(p,d,q)-GARCH(p,q) models with Normal or Student-t innovations. The
Student-t degrees of freedom are fixed by the user. Estimation is Nelder–Mead with
random restarts, with stationarity enforced by a penalty. `ag fit` writes a JSON
model file that `ag forecast` and `ag simulate` read. The seven defects of the June
2026 review (#128–#131, #134, #135, #140) are fixed and were checked in the code.

**Spike S1: speed.** Measured in a 4-vCPU cloud container against `arch` 9.0.0,
at 1,250 and 2,500 observations:

- `arch` fits a GARCH(1,1)-t in about 20 ms and a GJR(1,1)-t in about 28 ms on one
  core. For the backfill's roughly 1.6 million fits per model on four cores, that is
  about 2.2 h and 3.2 h.
- **`ag fit` always runs its bootstrap diagnostics** (three tests of 1,000
  replications each under Student-t), and cannot be told not to. A fit therefore
  takes **0.85–1.8 s**, and the backfill **4–9.5 days**.
- **The `ag` library without the diagnostics is as fast as `arch`.** Speed is a
  property of the CLI's defaults, not of the estimator.

**Spike S2: agreement.** `ag` against `arch` on 20 simulated GARCH-t series and on
50 real securities, 2010–2024, read from fafnir:

- **Parameter recovery** on the simulated series is equivalent: bias at most 0.004,
  RMSE about 0.014–0.022, for every parameter in both tools.
- **Parameters** on the real series agree in median to about 1e-3.
- **Log-likelihoods** agree within 1e-3 relative for all 50, **once `ag`'s Normal
  log-likelihood is corrected**: it omits −½·log 2π per observation.
- **Long-horizon forecasts do not agree**, and neither tool is wrong. Thirty
  series differ by more than 1% at some horizon (28 of 50 at 63–252 sessions under
  Student-t), up to 47% at 252 sessions where the persistence α+β was 0.9917 in one
  tool and 0.9966 in the other. The cause is the likelihood's initialisation: `arch`
  starts the variance recursion from a backcast, `ag` from the unconditional
  variance with ε²₋₁ = 0. Each tool's parameters maximise its own definition, and
  the forecast gaps track the difference in α+β (correlation 0.83).
- **One genuine `ag` miss:** on one series under Normal errors, `ag` converged to a
  local optimum that is worse under both definitions.
- **Defects confirmed by experiment:**
  - every handler failure exits 0, with the error on stdout;
  - repeated fits of the same data differ at about 1e-5, because the restart
    generator is seeded from `std::random_device`;
  - the model file embeds the wall-clock time it was written;
  - forecasts are written at six significant digits;
  - the Normal log-likelihood constant is missing.
- **Unverified in the spike, and an investigation here:** Ljung–Box on squared
  residuals after a GARCH fit returned 3519, which suggests it runs on
  unstandardised residuals.

**What follows from the spikes.** Neither condition for reverting to option B held:
`arch` was not wrong anywhere `ag` was right (the one real disagreement was `ag`'s),
and `arch` fits the backfill in hours. But a second, independent implementation of
GARCH(1,1) with its own code, written and maintained apart from norn, is exactly
what a test of norn's use of `arch` needs. arima-garch is that implementation,
provided its results can be trusted to the precision the comparison needs.

## Decision

1. **arima-garch's role in the forecast platform is the independent reference.**
   norn's CI cross-checks norn's GARCH(1,1) results, under Normal and Student-t
   innovations, against `ag`. arima-garch is **not** the production engine: norn
   does not call `ag` to produce a stored forecast, arima-garch is not installed on
   the warehouse host, and no bindings or batch mode are built for that purpose.

2. **The cross-check has two layers.** It is defined and run in norn; it is
   recorded here because it fixes what arima-garch must provide.
   - **At fixed parameters.** Given the same parameters, the same observations and
     the same initial state, the filtered conditional variances and the forecast at
     every horizon agree to **1e-10 relative**. This layer tests the recursion and
     the forecast formulas, and it is where the reference has to be exact.
   - **At fit level.** Each tool's fitted parameters are evaluated under both
     tools' likelihood definitions. A material shortfall by either tool, such as
     the local optimum S2 found, is a finding to investigate, never averaged away.
   - **Fitted long-horizon forecasts are not compared directly.** They differ
     legitimately by initialisation when persistence is near 1, and a loose
     tolerance would hide that difference rather than control it.

3. **What being a reference requires of arima-garch.** These become issues in
   milestone VM-A0 ([roadmap.md](../roadmap.md)). The first six are required before
   any backfill (the project's gate **G2**):
   1. **Failures are visible.** Every failure exits non-zero with a stable,
      documented code, the message goes to stderr, and a model or output file that
      could not be written is an error, not a warning.
   2. **Fits are deterministic.** The same data, specification and options give the
      same parameters, to the last bit. The restart generator has a fixed default
      seed, `--seed` overrides it, and the seed used is recorded in the model file.
   3. **The likelihood is complete and written down.** The Normal log-likelihood
      includes its −½·log 2π term, and the definition, including how the variance
      recursion is initialised, is documented, so a caller can evaluate the same
      quantity elsewhere.
   4. **Output does not depend on the clock.** The model file carries no wall-clock
      time unless asked for.
   5. **Numbers are written at full precision.** Every number written to a file
      round-trips to the same double (`max_digits10`); formatted tables are for the
      terminal only.
   6. **There is a filter-only path.** `ag filter` applies new observations to a
      saved model at fixed parameters, from a stated initial state, and writes the
      conditional variances, the log-likelihood and the updated model.

   Then, in the same milestone but not gating G2: `ag fit --no-diagnostics`, so the
   fit-level layer runs on many series in CI time; the innovation distribution and
   degrees of freedom stored in the model file; the Ljung–Box investigation; and a
   stale comment about stationarity.

4. **Limitations of the reference are stated, not fixed for this project.** They
   bound what the cross-check can cover, and each is an optional later issue:
   - **No GJR, EGARCH or skewed-t.** norn's GJR(1,1)-skew-t is checked by
     synthetic recovery and closed forms, not by arima-garch.
   - **No mean term at ARIMA(0,0,0).** A GARCH-only fit has a zero mean, so the
     cross-check compares zero-mean models (a zero-mean specification in `arch`, or
     a series demeaned before either tool sees it).
   - **Student-t degrees of freedom are fixed by the user, not estimated.** The
     fit-level layer gives `ag` the degrees of freedom `arch` estimated, so the two
     tools are compared on the variance parameters at a common df.
   - **Nelder–Mead with restarts**, with no standard errors or Hessian. A fit-level
     shortfall by `ag` is reported as such, not taken as evidence against `arch`.

5. **arima-garch's own conventions are unchanged.** Its version is still the git
   tag, computed by Release Drafter from pull-request labels
   ([versioning.md](../versioning.md)). Each fix is its own pull request, labelled
   `op-forecasts` and `milestone:VM-A0` for the project and with the Release
   Drafter labels for its kind and version bump. G2 is met by a tagged release that
   contains the six required fixes; norn's CI builds `ag` from that tag.

## Consequences

- arima-garch gains a consumer that depends on its numbers to 1e-10. A change that
  moves a filtered variance, a forecast or a log-likelihood is a change norn's CI
  sees the next time it moves to a new tag, and its release notes must say so.
- The fixes that make `ag` a reference also make it a better tool for any user:
  scripts can trust its exit status, and two runs of the same fit agree.
- The Normal log-likelihood fix moves every reported Normal log-likelihood, AIC and
  BIC. Parameter estimates do not move, because the term is constant in the
  parameters, but `ag select`'s choice between candidates with different numbers of
  residuals (different d) can. The release that carries it says so.
- The model file format grows: a seed, the innovation distribution and its df, and
  an optional timestamp. Files written by v1.3.0 still load.
- arima-garch stays out of the production path, so its speed, its missing models and
  its lack of bindings do not hold up the forecast platform, and it is not asked to
  become what `arch` already is.
- The cross-check covers GARCH(1,1) under Normal and Student-t only. GJR, skewed-t,
  EGARCH, HAR and EWMA are checked in norn by other means.

## Alternatives considered

- **arima-garch as the production GARCH engine (option B).** One implementation we
  own. Rejected on S1 and S2: about ten changes on the critical path before any
  backfill, a subprocess or new bindings for about 1.6 million fits per model, GJR
  and skewed-t to write from scratch, and two implementations of every model to keep
  in step. `arch` already has them, was not wrong where `ag` was right, and fits the
  backfill in hours.
- **No cross-check: test norn's use of `arch` only by closed forms and synthetic
  recovery.** Less to maintain. Rejected: recovery tests check that an estimator is
  roughly right, not that a recursion or a forecast formula is exactly right, and a
  single implementation checked only against itself cannot find its own mistakes.
- **Compare fitted forecasts directly, with a looser tolerance.** Simpler to state.
  Rejected: S2 showed fitted long-horizon forecasts legitimately differ by up to
  47% at 252 sessions because of initialisation; any tolerance wide enough to pass
  them would pass real errors too.
- **Another third-party oracle, such as R's `rugarch`.** Mature. Rejected: it adds
  R to norn's CI, and it is another tool nobody here maintains. arima-garch is
  already owned, already close to the standard, and fixable in this repository.
- **Retire arima-garch.** Nothing to maintain. Rejected: it would leave the forecast
  platform with one GARCH implementation and no independent check, and the fixes
  that make it a reference are small.
