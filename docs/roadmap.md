# Roadmap

What is planned for arima-garch, in which milestone, and why. Decisions are in
[adr/](adr/README.md); this file says what follows from them and in what order.
Each item below is a GitHub issue, filed at the forecast platform's gate G1
(2026-12-06) with its number in its heading, then a pull request.

## Contents

- [VM-A0: arima-garch as a reference](#vm-a0-arima-garch-as-a-reference)
- [The issues](#the-issues)
- [Later](#later)

## VM-A0: arima-garch as a reference

arima-garch is part of a larger project, "Operation Fafnir — Forecasts", which adds
return and volatility forecasts to the fafnir warehouse. Its milestones are numbered
once, in fafnir's
[forecasts master roadmap](https://github.com/rtrimble13/fafnir/blob/main/doc/plans/operation-fafnir-forecasts-master-roadmap.md),
and this file uses those numbers. The project's requirement IDs (RV1–RV17) are
defined there too.

- **Status (2026-12-27):** built. All ten issues (#162 to #171) are closed. The six
  marked **G2** were released in v1.4.0 (2026-12-06), and gate **G2** passed on
  2026-12-07 with norn's cross-check on that release. The other four are merged and
  waiting for v1.5.0.
- **Decision:** [ADR 0001](adr/0001-role-in-the-forecast-platform.md). arima-garch is
  the independent reference that norn's CI cross-checks its GARCH implementation
  against, not the production engine.
- **Depends on:** nothing but G1. It runs in parallel with the project's other first
  milestones.
- **Needed by:** norn's two-layer cross-check (the project's VM-A4), and gate **G2**
  (arima-garch readiness): no backfill starts until the six required fixes below are
  merged and released, and norn's cross-check passes on its committed fixture.
- **RV-IDs:** RV10 (tests), RV11 (roadmaps, ADRs and issues).

**Exit criteria.**

- [x] The six issues marked **G2** are merged and released in one tagged version (v1.4.0).
- [x] Every issue in the milestone is closed, or moved to [Later](#later) by the
  owner with a reason.
- [ ] `docs/cli.md` and `docs/file_formats.md` describe the CLI and the model file
  as released: the exit codes, `--seed`, `ag filter`, `--no-diagnostics`, the new
  model-file fields. (Written; `--no-diagnostics` and the newest model-file fields are
  released with v1.5.0.)
- [x] ADR 0001 is Accepted (2026-12-06).

**Releases.** Since [ADR 0002](adr/0002-every-version-on-main-is-a-release.md), merging
a pull request that raises `VERSION` publishes the release
([versioning.md](versioning.md)). When these issues were worked, the version was the
git tag, computed by Release Drafter from the labels on merged pull requests. Each issue below
is fixed in its own pull request. The pull request carries the project's labels
(`op-forecasts`, `milestone:VM-A0`) and the Release Drafter labels named in its issue:
one for its category (`fix`, `feature`, `documentation`) and one for its version bump
where the default `patch` is not right. Several of these fixes move a number or a
file format, so the release that contains them will be at least a minor version
(v1.4.0 at the earliest). Its release notes say which numbers moved: the Normal
log-likelihood, AIC and BIC, and every value written to a file.

**Order.** The six G2 issues first, exit codes and determinism before the rest
(every other fix's tests rely on a failing command failing, and on two runs
agreeing). Then the other four in any order.

| # | Issue | G2 | Priority | Release Drafter labels |
|---|---|---|---|---|
| [1](#1-ag-exits-non-zero-on-failure-and-reports-errors-on-stderr-162) | `ag` exits non-zero on failure, and reports errors on stderr | **yes** | P0 | `fix`, `minor` |
| [2](#2-fits-are-deterministic-a-fixed-default-seed---seed-and-the-seed-in-the-model-file-163) | Fits are deterministic: a fixed default seed, `--seed`, and the seed in the model file | **yes** | P0 | `fix`, `minor` |
| [3](#3-the-normal-log-likelihood-includes-its-constant-term-164) | The Normal log-likelihood includes its −½·log 2π term | **yes** | P0 | `fix`, `minor` |
| [4](#4-the-model-file-carries-no-wall-clock-time-by-default-165) | The model file carries no wall-clock time by default | **yes** | P0 | `fix`, `minor` |
| [5](#5-every-number-written-to-a-file-is-written-at-full-precision-166) | Every number written to a file is written at full precision | **yes** | P0 | `fix` |
| [6](#6-ag-filter-new-observations-at-fixed-parameters-from-a-saved-model-167) | `ag filter`: new observations at fixed parameters, from a saved model | **yes** | P0 | `feature` |
| [7](#7-ag-fit---no-diagnostics-168) | `ag fit --no-diagnostics` | no | P1 | `feature` |
| [8](#8-the-model-file-stores-the-innovation-distribution-and-its-degrees-of-freedom-169) | The model file stores the innovation distribution and its degrees of freedom | no | P1 | `fix`, `minor` |
| [9](#9-investigate-ljungbox-after-a-garch-fit-runs-on-unstandardised-residuals-170) | Investigate: Ljung–Box after a GARCH fit runs on unstandardised residuals | no | P1 | `fix` |
| [10](#10-stale-and-misleading-text-about-stationarity-and-the-student-t-default-171) | Stale and misleading text about stationarity and the Student-t default | no | P3 | `fix` |

## The issues

Every citation is `file:line` at `493d6c9` (v1.3.0), checked when this roadmap was
written. Each issue carries the labels `op-forecasts` and `milestone:VM-A0`, plus the
Release Drafter labels in the table above.

### 1. `ag` exits non-zero on failure, and reports errors on stderr (#162)

- **Labels:** `op-forecasts`, `milestone:VM-A0`, `fix`, `minor`
- **Priority:** P0. **Required for G2.**
- **Evidence.**
  - Every handler returns an exit code (`src/cli/Handlers.hpp:3-4`), but CLI11's
    `App::callback` takes a `std::function<void()>`, so the value each lambda
    returns is discarded (`src/cli/main.cpp:41`, `:77`, `:95`, `:121`, `:151`,
    `:174`). `main` then returns 0 unconditionally (`src/cli/main.cpp:179-180`).
  - Errors are printed to stdout: the shared exception handler
    (`src/cli/Handlers.hpp:23`) and each handler's own messages (for example
    `src/cli/handlers/FitHandler.cpp:38`, `:62`).
  - A failed write is a warning: a model that could not be saved
    (`FitHandler.cpp:76-78`, `SelectHandler.cpp:89`), a forecast or simulation file
    that could not be opened, which also returns 0 (`ForecastHandler.cpp:43-45`,
    `SimulateHandler.cpp:51-53`), and diagnostics that could not be saved
    (`DiagnosticsHandler.cpp:97-103`). No stream is checked after it is written
    (`ForecastHandler.cpp:48-52`).
- **Goal.** A caller, human or CI, can trust `ag`'s exit status: a command that did
  not do what it was asked exits non-zero, says why on stderr, and leaves stdout to
  the result.
- **Acceptance criteria.**
  - [ ] The handler's return value becomes the process's exit status for every
    subcommand.
  - [ ] Exit codes are stable and documented in `docs/cli.md`: `0` success; `1`
    unexpected error; `2` usage (bad or missing arguments); `3` input unreadable or
    invalid (data file, model file); `4` estimation failed (did not converge,
    optimizer error); `5` output could not be written.
  - [ ] Every error and warning goes to stderr. The report a command was asked for
    stays on stdout.
  - [ ] A model, forecast, simulation or diagnostics file that cannot be opened,
    written or closed cleanly is an error with exit `5`, never a warning.
  - [ ] A CLI test (run through `ctest`) checks the exit code and the stream for at
    least one failure of each kind, and that a successful command exits 0.

### 2. Fits are deterministic: a fixed default seed, `--seed`, and the seed in the model file (#163)

- **Labels:** `op-forecasts`, `milestone:VM-A0`, `fix`, `minor`
- **Priority:** P0. **Required for G2.**
- **Evidence.**
  - `Engine::fit` sets the optimizer seed to 0 (`src/api/Engine.cpp:44`), overriding
    the configuration's default of 42 (`include/ag/estimation/Optimizer.hpp:33`).
  - A seed of 0 seeds the restart generator from `std::random_device`
    (`src/estimation/Optimizer.cpp:293-299`; documented as "random seed from clock"
    at `include/ag/estimation/Optimizer.hpp:326`).
  - `ag select` refits its winner through the same path (`src/api/Engine.cpp:164`).
  - Spike S2 measured repeated fits of the same data differing at about 1e-5.
- **Goal.** The same data, specification and options give the same fitted
  parameters, to the last bit, on every run.
- **Acceptance criteria.**
  - [ ] `Engine::fit` uses a fixed default seed (the configuration's 42), not 0.
  - [ ] `ag fit` and `ag select` take `--seed N`. A seed of 0 is refused at the CLI
    rather than meaning "nondeterministic".
  - [ ] The seed used is recorded in the model file, and `docs/file_formats.md`
    documents the field.
  - [ ] A test fits the same series twice and requires identical parameters and,
    with issue 4 in place, a byte-identical model file.
  - [ ] A test shows that a different seed is accepted and recorded.

### 3. The Normal log-likelihood includes its constant term (#164)

- **Labels:** `op-forecasts`, `milestone:VM-A0`, `fix`, `minor`
- **Priority:** P0. **Required for G2.**
- **Evidence.**
  - The Normal branch accumulates ½·(log h_t + ε_t²/h_t) per observation, without
    ½·log 2π (`src/estimation/Likelihood.cpp:44`, `:56-57`; the same formula in the
    header, `include/ag/estimation/Likelihood.hpp:28-29`, `:54`).
  - The Student-t branch does include its constant
    (`src/estimation/Likelihood.cpp:63-66`), and the distribution comparison
    includes the Normal one (`src/selection/DistributionSelector.cpp:120`), so `ag`
    is inconsistent with itself.
  - The reported log-likelihood, AIC and BIC come from this value
    (`src/api/Engine.cpp:81-83`, `src/selection/ModelSelector.cpp:120-122`).
  - Spike S2: after adding the term, `ag` and `arch` log-likelihoods agree within
    1e-3 relative on all 50 real series.
- **Goal.** `ag`'s log-likelihood is the full Normal log-likelihood, documented
  precisely enough that another tool can compute the same number.
- **Acceptance criteria.**
  - [ ] The Normal negative log-likelihood adds ½·log 2π per observation.
  - [ ] The likelihood definition is documented in `Likelihood.hpp` and
    `docs/model_selection.md`: both distributions' formulas, which observations
    enter the sum (after differencing), and how the variance recursion starts
    (h₀ the unconditional variance, or the sample variance when that does not exist,
    with ε²₋₁ = 0; `src/models/garch/GarchModel.cpp:121-123`,
    `src/models/garch/GarchState.cpp:41-59`).
  - [ ] A test checks the Normal log-likelihood of a fixed series at fixed
    parameters against a value computed independently from the documented formula.
  - [ ] Parameter estimates are unchanged by the fix (a test on a fixed series).
  - [ ] The release notes say that Normal log-likelihoods, AIC and BIC move, and that
    `ag select`'s choice can move between candidates with different d, since the
    omitted term scales with the number of residuals.

### 4. The model file carries no wall-clock time by default (#165)

- **Labels:** `op-forecasts`, `milestone:VM-A0`, `fix`, `minor`
- **Priority:** P0. **Required for G2.**
- **Evidence.**
  - `ModelMetadata`'s default constructor stamps `system_clock::now()`
    (`src/io/Json.cpp:13-29`, `:33`), and every saved model uses it
    (`src/io/Json.cpp:90`).
  - The reader requires the field (`src/io/Json.cpp:315`).
  - The format is documented with it (`docs/file_formats.md:181`, `:231`).
- **Goal.** Saving the same model twice gives the same bytes.
- **Acceptance criteria.**
  - [ ] By default the model file has no timestamp.
  - [ ] An explicit option (for example `--timestamp`) adds it, for users who want it.
  - [ ] The reader accepts files with or without it, so v1.3.0 files still load.
  - [ ] `docs/file_formats.md` says the field is optional and off by default.
  - [ ] A test saves the same model twice and requires byte-identical files.

### 5. Every number written to a file is written at full precision (#166)

- **Labels:** `op-forecasts`, `milestone:VM-A0`, `fix`
- **Priority:** P0. **Required for G2.**
- **Evidence.**
  - `ag forecast` writes its CSV through a plain `std::ofstream` at the default six
    significant digits (`src/cli/handlers/ForecastHandler.cpp:42-52`).
  - The two simulation commands do the same
    (`src/cli/handlers/SimulateHandler.cpp:57-58`,
    `src/cli/handlers/SimulateFromModelHandler.cpp:65-66`).
  - `CsvWriter`'s default is six fixed decimals (`include/ag/io/CsvWriter.hpp:58`);
    its maximum-precision branch exists (`src/io/CsvWriter.cpp:25-26`) but is not
    the default.
  - The terminal table (`ForecastHandler.cpp:36`) is display only, and stays
    formatted.
- **Goal.** A number `ag` writes to a file reads back as the same double, so a
  comparison at 1e-10 relative is a comparison of the computation, not of the
  printing.
- **Acceptance criteria.**
  - [ ] Every numeric value written to a CSV file is written with
    `std::numeric_limits<double>::max_digits10` significant digits (or a shortest
    round-trip format).
  - [ ] `CsvWriter`'s default is full precision. Fixed decimals are opt-in.
  - [ ] A test writes forecasts, reads them back, and requires bit-identical doubles.
  - [ ] A test confirms the model file's JSON round-trips every double exactly.

### 6. `ag filter`: new observations at fixed parameters, from a saved model (#167)

- **Labels:** `op-forecasts`, `milestone:VM-A0`, `feature`
- **Priority:** P0. **Required for G2.**
- **Evidence.**
  - The CLI has no way to apply observations at fixed parameters. `ag forecast`
    forecasts from the saved state only (`ForecastHandler.cpp:16-25`), and
    `ag diagnostics` recomputes residuals without writing state.
  - The library already has the operation: `Engine::fit` applies each observation
    to the fitted model with `update` (`src/api/Engine.cpp:61-63`).
  - The model file already carries the state a filter needs: the variance history,
    the squared-residual history and the initial variance
    (`src/io/Json.cpp:75-80`).
- **Goal.** norn's fixed-parameter cross-check can hand `ag` a parameter set, an
  initial state and a series, and get back the filtered variances, the
  log-likelihood and the forecasts, with no estimation involved.
- **Acceptance criteria.**
  - [ ] `ag filter -m MODEL -d DATA [-o UPDATED_MODEL] [--out-series FILE]` applies
    each observation in `DATA` to the model at its saved parameters.
  - [ ] It writes, at full precision, a row per observation with the residual, the
    conditional variance and the standardised residual. It also writes the
    log-likelihood of the observations at the fixed parameters, under the
    documented definition (issue 3).
  - [ ] `-o` writes the updated model, whose state continues from the last
    observation, so `ag forecast` on it forecasts from there.
  - [ ] The initial state can be stated: an option sets the initial conditional
    variance and pre-sample squared residual. A caller can then match another
    tool's initialisation, such as `arch`'s backcast. Without the option, the
    model's saved state is used.
  - [ ] The innovation distribution for the log-likelihood comes from the model
    file once issue 8 stores it, or from `--t-dist DF` or a Normal flag. A model
    file that does not state it, with no flag given, is refused, never assumed.
  - [ ] `docs/cli.md` documents the minimal model file a caller writes by hand to
    filter at parameters estimated elsewhere.
  - [ ] Tests: filtering a series in one call and in two consecutive calls gives
    identical variances and log-likelihood. For GARCH(1,1), the filtered variances
    match the recursion computed independently in the test to 1e-12 relative.

### 7. `ag fit --no-diagnostics` (#168)

- **Labels:** `op-forecasts`, `milestone:VM-A0`, `feature`
- **Priority:** P1. Not required for G2.
- **Evidence.**
  - `ag fit` always asks for diagnostics: `FitHandler.cpp:60` passes
    `compute_diagnostics = true`.
  - `Engine::fit` then runs the residual tests and the distribution comparison
    (`src/api/Engine.cpp:86-129`). Under Student-t with df below 30 these are
    bootstrapped (`src/diagnostics/DiagnosticReport.cpp:87`), 1,000 replications
    each by default (`include/ag/diagnostics/DiagnosticReport.hpp:159`).
  - Spike S1: 0.85–1.8 s a fit, against about 20 ms for the estimator alone.
- **Goal.** The fit-level cross-check can fit many series in CI time.
- **Acceptance criteria.**
  - [ ] `ag fit --no-diagnostics` skips the diagnostics and the distribution
    comparison. The default is unchanged.
  - [ ] The text report says the diagnostics were not run; it never shows them as
    passed.
  - [ ] The fitted parameters are identical with and without the flag (a test).
  - [ ] `docs/cli.md` documents the flag and the cost it avoids.

### 8. The model file stores the innovation distribution and its degrees of freedom (#169)

- **Labels:** `op-forecasts`, `milestone:VM-A0`, `fix`, `minor`
- **Priority:** P1. Not required for G2 (`ag filter` takes the distribution as a
  flag until this lands).
- **Evidence.**
  - The model file holds metadata, spec, parameters and state only
    (`src/io/Json.cpp:88-105`).
  - The fit knows the distribution and its df (`src/api/Engine.cpp:72-73`), but they
    never reach the file.
  - `ag simulate` from a saved model calls `simulate(length, seed)`
    (`src/cli/handlers/SimulateFromModelHandler.cpp:50`), whose default distribution
    is Normal (`include/ag/simulation/ArimaGarchSimulator.hpp:90-92`). A Student-t
    model is therefore simulated as Normal, silently.
- **Goal.** A saved model says what it is, and every command that reads it uses
  that.
- **Acceptance criteria.**
  - [ ] The model file records the innovation distribution and, for Student-t, its
    degrees of freedom.
  - [ ] `ag simulate`, `ag forecast` and `ag filter` use them.
  - [ ] A v1.3.0 file without the field loads as Normal, and the command says so on
    stderr.
  - [ ] `docs/file_formats.md` documents the field.
  - [ ] A test saves a Student-t model, reloads it, and checks that a simulation
    uses Student-t innovations.

### 9. Investigate: Ljung–Box after a GARCH fit runs on unstandardised residuals (#170)

- **Labels:** `op-forecasts`, `milestone:VM-A0`, `fix`
- **Priority:** P1. Not required for G2: norn does not use `ag`'s diagnostics.
- **Evidence.**
  - Spike S2 saw a Ljung–Box statistic of 3519 on squared residuals after a GARCH
    fit.
  - The code squares the raw residuals `eps_t` (`src/diagnostics/DiagnosticReport.cpp:66-69`),
    not the standardised `std_eps_t` (`include/ag/diagnostics/Residuals.hpp:26-28`),
    and runs the residual test on `eps_t` too (`DiagnosticReport.cpp:91-98`, squared
    at `:100-107`). Only Jarque–Bera uses the standardised residuals (`:110`).
  - After a GARCH fit, the squared-residual test on raw ε² detects the
    heteroskedasticity the model has already captured. The usual test (Li–Mak,
    McLeod–Li) is on squared standardised residuals.
  - The degrees of freedom subtract every parameter, GARCH included, from both tests
    (`DiagnosticReport.cpp:72-81`). The usual adjustment differs between the two
    tests.
- **Goal.** `ag diagnostics` tests what a reader of its report thinks it tests.
- **Acceptance criteria.**
  - [ ] Confirmed on a simulated GARCH(1,1) series with the true parameters, and the
    finding is written in the issue.
  - [ ] When a GARCH component is present, both Ljung–Box tests use standardised
    residuals. The degrees-of-freedom adjustment is stated with its source.
  - [ ] A test on a simulated, correctly specified GARCH series: the squared
    standardised-residual test does not reject at 5% for a fixed seed. On the raw
    residuals it would.
  - [ ] The report and `docs/file_formats.md` say which residuals each test uses.

### 10. Stale and misleading text about stationarity and the Student-t default (#171)

- **Labels:** `op-forecasts`, `milestone:VM-A0`, `fix`
- **Priority:** P3. Not required for G2.
- **Evidence.**
  - `src/report/FitSummary.cpp:55` says AR stationarity is "reported; not enforced
    during fitting". Since #158 the fit's objective refuses a non-stationary AR
    (`src/estimation/FitDriver.cpp:96-104`).
  - `src/report/FitSummary.cpp:130` tells the user that ARIMA stationarity "requires
    sum of AR coefficients < 1". That is necessary, not sufficient. The code checks
    the roots (`isStationary`).
  - The `--t-dist` help text on `fit` and `sim` names a default of 2.0
    (`src/cli/main.cpp:39`, `:119`), a value the engine rejects
    (`include/ag/api/Engine.hpp:188-190`).
- **Goal.** What `ag` says about itself is true.
- **Acceptance criteria.**
  - [ ] The comment at `FitSummary.cpp:55` says AR stationarity is enforced and MA
    invertibility is reported only.
  - [ ] The report's note states the stationarity conditions correctly.
  - [ ] The `--t-dist` help names no default that the engine refuses.

## Later

Not in VM-A0, and not required for arima-garch's role as a reference
([ADR 0001](adr/0001-role-in-the-forecast-platform.md), decision 4). They are known
limitations of the reference, stated wherever the cross-check's coverage is
described. Each would be an optional issue, labelled `op-forecasts` with no
milestone, taken up only if the owner wants arima-garch to cover more.

- **A mean term for GARCH-only fits.** ARIMA(0,0,0) estimates no intercept: the
  parameter vector includes one only when the ARIMA part is not zero-order
  (`src/estimation/ParameterVector.cpp:9-13`, `:72-73`;
  `include/ag/models/ArimaGarchSpec.hpp:70`). A `--mean zero|constant` option would
  let a GARCH-only fit estimate a constant mean. Labels `feature`, `minor`. P3.
- **Estimated Student-t degrees of freedom.** The df is fixed by the user
  (`src/cli/main.cpp:38-43`). It is not counted in AIC or BIC
  (`src/api/Engine.cpp:78-79`). Estimating it jointly by maximum likelihood, and
  counting it, would make `ag`'s Student-t fits comparable to `arch`'s without
  handing it `arch`'s df. Labels `feature`, `minor`. P3.
- **The local optimum S2 found** on one real series under Normal errors. Worth an
  investigation of the restart scheme if the fit-level cross-check keeps finding
  `ag` short. P3.
- **GJR, EGARCH, skewed-t, variance targeting, bindings, a batch mode.** Not planned.
  The forecast platform gets them from `arch`, and arima-garch does not need them to
  be a reference.
