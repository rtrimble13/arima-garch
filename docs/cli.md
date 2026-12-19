# CLI Documentation

The `ag` command-line tool provides a comprehensive interface for ARIMA-GARCH time series modeling. This document describes the available subcommands and their usage.

## Installation

After building the project, the `ag` executable location depends on your build method:

- **If using Make + Ninja**: `build/ninja-release/src/ag`
- **If using direct CMake**: `build/src/ag`

```bash
# Add to PATH (optional) - adjust path based on build method
export PATH="/path/to/arima-garch/build/ninja-release/src:$PATH"  # For Make
# or
export PATH="/path/to/arima-garch/build/src:$PATH"                # For direct CMake
```

## General Usage

```bash
ag [subcommand] [options]
```

To see available subcommands:

```bash
ag --help
```

To see version information:

```bash
ag --version
```

## Exit codes

Every subcommand exits with one of these codes. They are stable: a script or CI job
can rely on them.

| Code | Meaning | Examples |
|---|---|---|
| `0` | Success: the command did everything it was asked | `--help`, `--version`, a fit whose model file was written |
| `1` | Unexpected error | an internal failure not covered below |
| `2` | Usage: bad or missing arguments | a missing required option, an unknown option, a malformed order (`-a 1,x`), a negative order, an unknown `--criterion`, `--t-dist` of 2 or less, a horizon, length or path count below 1 |
| `3` | An input is unreadable or invalid | a data file that does not exist or cannot be parsed, a model file that cannot be read or lacks a required field, data with a non-finite value, too few observations |
| `4` | Estimation failed | the optimizer did not converge, the estimator could not initialise (for example, too few observations left after differencing), the likelihood is not finite at the start or the optimizer ended at an infeasible point (for example, data near 1e308), every candidate in `select` failed |
| `5` | An output could not be written | a model, forecast, simulation or diagnostics file that cannot be opened, written or closed cleanly |

**Streams.** Every error and warning is written to stderr, as a single line starting
with `Error:` or `Warning:` (argument errors are CLI11's own message). stdout carries only
the report the command was asked for, and the progress lines that precede it. A file
that could not be written is always an error with exit code `5`, never a warning: when
`ag fit -o model.json` exits `0`, `model.json` was written in full.

## Subcommands

### 1. `fit` - Fit ARIMA-GARCH Model

Fit an ARIMA-GARCH model to time series data and generate a comprehensive fit summary report.

**Usage:**
```bash
ag fit -d <data_file> -a <arima_order> -g <garch_order> [-o <output_file>]
```

**Options:**
- `-d, --data` (required): Input data file in CSV format
- `-a, --arima` (required): ARIMA order as `p,d,q` (e.g., `1,1,1`)
- `-g, --garch` (required): GARCH order as `p,q` (e.g., `1,1`)
- `-o, --output` (optional): Output model file in JSON format
- `--t-dist FLOAT` (optional): Use Student-t innovations with these degrees of freedom, which must be greater than 2 (e.g., `--t-dist 5.0`). Without it, innovations are Normal; the flag has no default value
- `--timestamp` (optional): Record the time the model file was written (`metadata.timestamp`). Off by default, so the same fit always writes the same bytes
- `--no-diagnostics` (optional): Skip the residual diagnostics (Ljung–Box, Jarque–Bera, ADF) and the Normal vs Student-t comparison that `fit` runs after estimating. The fitted parameters and the model file are identical with and without it; only the report changes, and it says the diagnostics were not run (never that they passed). The cost it avoids is large under Student-t with df < 30, where the tests are bootstrapped with 1,000 replications each: in one run on 500 observations, a GARCH(1,1) fit with `--t-dist 6` took 0.17 s with diagnostics and 0.008 s without (the cost grows with the series' length). Use it when fitting many series (for example, a fit-level cross-check in CI) and run `ag diagnostics` on the models you want to test
- `--seed N` (default: 42): Seed of the optimizer's random restarts, a positive integer. Fits are deterministic: the same data, orders, options and seed give the same parameters on every run, to the last bit. The seed is recorded in the model file (`metadata.seed`). `--seed 0` is refused (exit `2`): it used to mean "seed from the system's random device", which made fits irreproducible.
- `--no-header` (optional): CSV file has no header row (default: expect header)

**Example:**
```bash
# Fit ARIMA(1,1,1)-GARCH(1,1) model to data with Gaussian innovations (default)
ag fit -d timeseries.csv -a 1,1,1 -g 1,1 -o fitted_model.json

# Fit with Student-t innovations (df=5)
ag fit -d returns.csv -a 2,0,1 -g 1,1 --t-dist 5.0 -o model_student_t.json

# Fit without saving the model
ag fit -d returns.csv -a 2,0,1 -g 1,1
```

**Output:**
- Model convergence information and the seed used
- Innovation distribution used (Normal or Student-t with df)
- AIC, BIC, and log-likelihood
- Parameter estimates
- Distribution comparison (when fitted with Gaussian, shows if Student-t would be better)
- Diagnostic test results (Ljung-Box, Jarque-Bera)
- Full fit summary report

### 2. `select` - Automatic Model Selection

Automatically select the best ARIMA-GARCH model from a grid of candidate specifications using information criteria or cross-validation. The selection process evaluates models using Gaussian innovations and includes distribution comparison to recommend Student-t if it provides a better fit.

**Usage:**
```bash
ag select -d <data_file> [--max-p <p>] [--max-d <d>] [--max-q <q>] \
          [--max-garch-p <P>] [--max-garch-q <Q>] [-c <criterion>] [-o <output_file>]
```

**Options:**
- `-d, --data` (required): Input data file in CSV format
- `--max-p` (default: 2): Maximum ARIMA AR order
- `--max-d` (default: 1): Maximum ARIMA differencing order
- `--max-q` (default: 2): Maximum ARIMA MA order
- `--max-garch-p` (default: 1): Maximum GARCH p order
- `--max-garch-q` (default: 1): Maximum GARCH q order
- `-c, --criterion` (default: BIC): Selection criterion (`BIC`, `AIC`, `AICc`, or `CV`). Any other value is refused (exit `2`)
- `-o, --output` (optional): Output model file in JSON format
- `--top-k` (optional): Display top K models in ranking table
- `--timestamp` (optional): Record the time the model file was written, as for `fit`
- `--seed N` (default: 42): Seed of the optimizer's random restarts, used for every candidate's fit and for the final fit of the selected model. As for `fit`, the result is deterministic, the seed is recorded in the model file, and `--seed 0` is refused (exit `2`)
- `--no-header` (optional): CSV file has no header row (default: expect header)

**Example:**
```bash
# Select best model using BIC (default)
ag select -d timeseries.csv -o best_model.json

# Search larger model space with AIC criterion
ag select -d returns.csv --max-p 3 --max-q 3 --max-garch-p 2 --max-garch-q 2 -c AIC

# Use cross-validation for selection (slower but better forecast accuracy)
ag select -d data.csv -c CV -o cv_selected_model.json
```

**Output:**
- Number of candidates evaluated
- Number of candidates that failed to fit
- Best model specification
- Model fit statistics and diagnostics
- **Distribution comparison**: Recommendation on whether Student-t innovations would provide better fit
- Full fit summary report for the selected model

**Note:** If the distribution comparison suggests Student-t would be better, consider refitting the selected model with `--t-dist` option using the `fit` command.

**For detailed information about selection criteria, candidate generation, and best practices, see [Model Selection Documentation](model_selection.md).**

### 3. `forecast` - Generate Forecasts

Generate h-step ahead forecasts from a fitted model.

**Usage:**
```bash
ag forecast -m <model_file> [-n <horizon>] [-o <output_file>]
```

**Options:**
- `-m, --model` (required): Input model file in JSON format
- `-n, --horizon` (default: 10): Forecast horizon (number of steps ahead)
- `-o, --output` (optional): Output forecast file in CSV format

**Example:**
```bash
# Generate 10-step ahead forecasts
ag forecast -m fitted_model.json

# Generate 30-step forecasts and save to file
ag forecast -m best_model.json -n 30 -o forecasts.csv
```

**Output:**
- Table of mean forecasts and standard deviations for each step (rounded, for display)
- Optional CSV file with columns: `step`, `mean`, `variance`, `std_dev`, every value at full precision (it reads back as the same double; see [File Formats](file_formats.md#output-data-format))

### 4. `sim` - Simulate Synthetic Data

Simulate synthetic time series data from an ARIMA-GARCH model with default parameters.

**Usage:**
```bash
ag sim -a <arima_order> -g <garch_order> -o <output_file> [-n <length>] [-s <seed>] [--t-dist <df>]
```

**Options:**
- `-a, --arima` (required): ARIMA order as `p,d,q` (e.g., `1,1,1`)
- `-g, --garch` (required): GARCH order as `p,q` (e.g., `1,1`)
- `-o, --output` (required): Output data file in CSV format
- `-n, --length` (default: 1000): Number of observations to simulate
- `-s, --seed` (default: 42): Random seed for reproducibility
- `--t-dist FLOAT` (optional): Use Student-t innovations with these degrees of freedom, which must be greater than 2 (e.g., `--t-dist 3.0`). Without it, innovations are Normal; the flag has no default value

**Example:**
```bash
# Simulate 1000 observations from ARIMA(1,1,1)-GARCH(1,1) with Gaussian innovations
ag sim -a 1,1,1 -g 1,1 -o synthetic_data.csv

# Simulate with Student-t innovations (df=4)
ag sim -a 2,0,1 -g 1,1 -n 5000 --t-dist 4.0 -o heavy_tail_data.csv

# Simulate 5000 observations with custom seed
ag sim -a 2,0,1 -g 1,1 -n 5000 -s 12345 -o large_sample.csv
```

**Output:**
- CSV file with columns: `observation`, `return`, `volatility`, at full precision
- Console message confirming successful simulation and distribution used

**Note:** The simulation uses default parameter values. For custom parameters, use the library API directly or modify and re-save a model JSON file.

### 5. `simulate` - Simulate from Saved Model

Generate multiple simulation paths from a saved model file.

**Usage:**
```bash
ag simulate -m <model_file> [-p <num_paths>] [-n <length>] [-s <seed>] -o <output_file> [--stats]
```

**Options:**
- `-m, --model` (required): Input model file in JSON format
- `-p, --paths` (default: 1): Number of simulation paths to generate
- `-n, --length` (default: 1000): Number of observations per path
- `-s, --seed` (default: 42): Random seed for reproducibility
- `-o, --output` (required): Output CSV file (e.g., `sim_returns.csv`)
- `--stats`: Compute and display summary statistics

**Example:**
```bash
# Simulate 3 paths of 1000 observations each from a fitted model
ag simulate -m fitted_model.json -p 3 -n 1000 -s 42 -o sim_returns.csv

# Simulate single path with statistics
ag simulate -m best_model.json -p 1 -n 500 -s 123 -o sim_path.csv --stats

# Generate many paths for Monte Carlo analysis
ag simulate -m model.json -p 100 -n 252 -s 42 -o monte_carlo.csv
```

**Output:**
- CSV file with columns: `path`, `observation`, `return`, `volatility`, at full precision
- Optional summary statistics (mean, std dev, min, max, skewness, kurtosis)
- First path values displayed for reproducibility verification

**Key Features:**
- **Reproducibility**: Same seed produces identical first path values
- **Multiple paths**: Generate N independent simulation paths with different realizations
- **Loaded parameters**: Uses the exact parameters from your fitted model
- **Statistical summary**: Optional aggregate statistics across all paths

### 6. `diagnostics` - Run Diagnostic Tests

Run diagnostic tests on a fitted model with the original data.

**Usage:**
```bash
ag diagnostics -m <model_file> -d <data_file> [-o <output_file>]
```

**Options:**
- `-m, --model` (required): Input model file in JSON format
- `-d, --data` (required): Input data file in CSV format
- `-o, --output` (optional): Output diagnostics file in JSON format

**Example:**
```bash
# Run diagnostics and display results
ag diagnostics -m fitted_model.json -d timeseries.csv

# Run diagnostics and save results to JSON
ag diagnostics -m best_model.json -d returns.csv -o diagnostics.json
```

**Output:**
- Ljung-Box test results for standardized residuals
- Ljung-Box test results for squared standardized residuals (Li–Mak)
- Jarque-Bera test results (normality test)
- Optional JSON file with detailed test statistics

### 7. `filter` - Apply Observations at Fixed Parameters

Pass new observations through a saved model at its parameters, with no estimation, and
report what the model's recursion produced: each observation's residual, conditional
variance and standardized residual, and the log-likelihood of the observations. The
updated model, whose state continues from the last observation, can be saved and
forecast from. This is how another tool's GARCH implementation is checked against `ag`
at fixed parameters: hand `ag` the same parameters, initial state and series, and
compare the variances, the log-likelihood and the forecasts.

**Usage:**
```bash
ag filter -m <model_file> -d <data_file> [--normal | --t-dist <df>] \
          [-o <updated_model>] [--out-series <file>] [--out-summary <file>] \
          [--initial-variance <h0>] [--initial-sq-residual <e0sq>]
```

**Options:**
- `-m, --model` (required): Model file (JSON). A fitted model's file, or a minimal one
  written by hand (below)
- `-d, --data` (required): Observations to apply, in CSV format.
  For a model with d > 0, these are levels; the model differences them
- `--normal` or `--t-dist DF` (optional, not both): The innovation distribution for the
  log-likelihood. Without either, the model's own distribution is used (the model file's
  `innovation`, written by `ag fit` and `ag select`). A file without it, such as a
  minimal one written by hand, is taken as Normal and the command says so on stderr.
  `--t-dist` takes the same degrees of freedom as `fit` (> 2)
- `-o, --output` (optional): Write the updated model: the same parameters, with the
  state after the last observation. `ag forecast` on it forecasts from there, and
  `ag filter` on it continues the series. Its metadata keeps the input file's `seed`;
  `--timestamp` adds the time
- `--out-series FILE` (optional): Write one row per observation, at full precision:
  `observation,residual,variance,std_residual,loglik`. `observation` is the 1-based row
  of the observation in the data file; `residual` is εₜ (on the differenced scale when
  d > 0), `variance` hₜ, `std_residual` εₜ/√hₜ, `loglik` the observation's term of the
  log-likelihood
- `--out-summary FILE` (optional): Write a JSON object with `log_likelihood`,
  `observations` (rows read), `observations_filtered` (rows with an innovation),
  `distribution` and `df` (`null` for Normal)
- `--initial-variance H0` (optional, > 0): Start the recursion from this pre-sample
  conditional variance: every hₜ₋ⱼ before the first observation is set to H0
- `--initial-sq-residual E0SQ` (optional, ≥ 0): Start the recursion from this pre-sample
  squared residual: every ε²ₜ₋ᵢ before the first observation is set to E0SQ
- `--no-header` (optional): CSV file has no header row (default: expect header)

**The initial state.** Without the two `--initial-*` options, the recursion starts from
the model file's saved `state`. A fitted model's file holds the state after its last
observation, so filtering new observations continues the series. A model file with no
`state` block starts fresh: hₜ₋ⱼ = h₀ = ω / (1 − Σα − Σβ), the unconditional variance,
and ε²ₜ₋ᵢ = 0, which is the initialization a fit uses (see
[the log-likelihood](model_selection.md#the-log-likelihood)). To match another tool's
initialization, state it: `arch`, for example, starts its GARCH(1,1) recursion from a
backcast b, with σ²₁ = ω + α·b + β·b, which `--initial-variance b
--initial-sq-residual b` reproduces. For GARCH(1,1) the first filtered variance is
h₁ = ω + α·E0SQ + β·H0.

**The log-likelihood** is the documented one: the sum, over the rows written, of each
observation's term, −½(log 2π + log hₜ + εₜ²/hₜ) under `--normal`, or the unit-variance
Student-t term under `--t-dist`. Filtering a series from a fresh model at a fit's
parameters gives the log-likelihood the fit reported. It is printed on stdout at full
precision (`Log-likelihood: …`) and written to `--out-summary`.

**Observations that produce no row.** A model with d > 0 needs d levels before it has a
difference. A fitted model's file carries its last levels, so every new observation
produces a row. A fresh model (no `state.differencer`) consumes the first d
observations priming its differencing; they produce no row, and the command says how
many.

**A minimal model file.** To filter at parameters estimated elsewhere, write the
specification and the parameters; nothing else is required:

```json
{
  "spec": {"arima": {"p": 0, "d": 0, "q": 0}, "garch": {"p": 1, "q": 1}},
  "parameters": {
    "arima": {"intercept": 0.0, "ar_coef": [], "ma_coef": []},
    "garch": {"omega": 0.02, "alpha_coef": [0.09], "beta_coef": [0.87]}
  }
}
```

`garch.p` is the number of GARCH (β) terms and `garch.q` the number of ARCH (α) terms;
`alpha_coef` has `q` entries and `beta_coef` `p`. With ARIMA(0,0,0) the mean is the
constant `intercept` (0.0 for a zero-mean model). An ARIMA-only model (`garch.p` and
`garch.q` both 0) filters with its constant variance `omega`, which `ag fit` sets to the
residual variance; it has no variance recursion, so `--initial-variance` and
`--initial-sq-residual` are refused for it (exit `2`). Write numbers with all their digits (for
example, Python's `repr`); JSON numbers are read back exactly.

**Example:**
```bash
# Filter 500 returns through hand-written parameters, from arch's backcast b = 1.37
ag filter -m params.json -d returns.csv --t-dist 7.5 \
  --initial-variance 1.37 --initial-sq-residual 1.37 \
  --out-series filtered.csv --out-summary filtered.json -o updated.json

# Then forecast from the last observation
ag forecast -m updated.json -n 252 -o forecasts.csv

# Continue a fitted model with new data
ag filter -m fitted_model.json -d new_returns.csv --normal -o fitted_model_updated.json
```

## Data Format

### Input Data (CSV)

The CLI expects a CSV header unless you pass `--no-header`. A single numeric measurement column can be read directly:

```csv
returns
0.012
-0.005
0.018
...
```

The `fit`, `select`, `diagnostics` and `filter` commands read the `return` column from
the `observation,return,volatility` CSV written by `ag sim`. For other shapes,
inference skips a column named `observation` and columns containing the exact
sequence 1 through the number of rows. If more than one numeric candidate
remains, or none remains, the command reports the available columns and exits 3.

Use `--column NAME|INDEX` to make a deliberate choice. Names match one CSV
header exactly. Column indexes start at 1 and also work with `--no-header`.
If a number names one header and also points to a different position, the
command exits 3. Use `--column name:1` for the header `1`, or
`--column index:1` for the first column. Use `name:` for any numeric
header when selecting by name. Explicit selections may choose a counter
if it is the series you want to analyze.

Missing or duplicate column names and unusable values exit 3. Invalid index
syntax such as `0` and names supplied with `--no-header` exit 2.

```bash
ag fit -d observations.csv -a 0,0,0 -g 1,1 --column returns
ag fit -d raw.csv --no-header -a 0,0,0 -g 1,1 --column 2
```

**For detailed CSV format specifications and requirements, see [File Formats Documentation](file_formats.md).**

### Model Files (JSON)

Models are saved and loaded in JSON format containing:
- Model specification (ARIMA and GARCH orders)
- Parameter estimates
- Model state (for sequential forecasting)
- Metadata (version, the fit's seed, and the time it was written if `--timestamp` was given)

Example model JSON structure:

```json
{
  "spec": {
    "arima": {"p": 1, "d": 1, "q": 1},
    "garch": {"p": 1, "q": 1}
  },
  "parameters": {
    "arima": {
      "intercept": 0.05,
      "ar_coef": [0.6],
      "ma_coef": [0.3]
    },
    "garch": {
      "omega": 0.01,
      "alpha_coef": [0.1],
      "beta_coef": [0.85]
    }
  },
  ...
}
```

**For complete model JSON schema and field descriptions, see [File Formats Documentation](file_formats.md#model-files-json).**

## Workflow Examples

### Example 1: Basic Fitting and Forecasting

```bash
# 1. Fit a model to your data
ag fit -d my_returns.csv -a 1,1,1 -g 1,1 -o my_model.json

# 2. Generate forecasts
ag forecast -m my_model.json -n 20 -o my_forecasts.csv

# 3. Run diagnostics to check model adequacy
ag diagnostics -m my_model.json -d my_returns.csv
```

### Example 2: Model Selection Workflow

```bash
# 1. Automatically select the best model
ag select -d my_returns.csv --max-p 2 --max-q 2 -c BIC -o best_model.json

# 2. Generate forecasts from selected model
ag forecast -m best_model.json -n 30 -o forecasts.csv

# 3. Verify model with diagnostics
ag diagnostics -m best_model.json -d my_returns.csv -o diag_results.json
```

### Example 3: Simulation Study

```bash
# 1. Simulate synthetic data with default parameters (Gaussian)
ag sim -a 1,1,1 -g 1,1 -n 1000 -s 42 -o synthetic.csv

# 2. Fit a model to the synthetic data
ag fit -d synthetic.csv -a 1,1,1 -g 1,1 -o recovered_model.json

# 3. Compare recovered parameters with true parameters
# (inspect recovered_model.json to verify parameter recovery)
```

### Example 4: Student-t Innovation Workflow

```bash
# 1. Fit a model with Gaussian innovations (default)
ag fit -d market_returns.csv -a 1,0,1 -g 1,1 -o gaussian_model.json

# 2. Check distribution comparison in the output
# If Student-t is recommended, refit with Student-t innovations:
ag fit -d market_returns.csv -a 1,0,1 -g 1,1 --t-dist 5.0 -o student_t_model.json

# 3. Simulate heavy-tailed data using Student-t for stress testing
ag sim -a 1,0,1 -g 1,1 -n 1000 --t-dist 4.0 -o stress_scenario.csv
```

### Example 5: Monte Carlo Simulation from Fitted Model

```bash
# 1. Fit a model to real data
ag fit -d market_returns.csv -a 1,0,1 -g 1,1 -o market_model.json

# 2. Generate multiple simulation paths for risk analysis
ag simulate -m market_model.json -p 1000 -n 252 -s 42 -o mc_simulations.csv --stats

# 3. Analyze the distribution of simulated paths
# (use external tools or Python/R to analyze mc_simulations.csv)
```

### Example 6: Reproducibility Check

```bash
# 1. Fit and save a model
ag fit -d data.csv -a 1,1,1 -g 1,1 -o model.json

# 2. Generate simulation with specific seed
ag simulate -m model.json -p 1 -n 100 -s 12345 -o sim1.csv --stats

# 3. Verify reproducibility - should produce identical first path
ag simulate -m model.json -p 1 -n 100 -s 12345 -o sim2.csv --stats

# 4. Compare the first path values (should be identical)
```

## Tips and Best Practices

### Model Specification

- **Start simple**: Begin with low-order models like ARIMA(1,1,1)-GARCH(1,1)
- **Use model selection**: Let the `select` subcommand find the optimal orders
- **Check diagnostics**: Always run diagnostics to verify model adequacy

### Data Preparation

- **Sufficient data**: ARIMA-GARCH models require at least 100-200 observations for reliable estimation
- **Stationarity**: Consider differencing (d > 0) for non-stationary series
- **Outliers**: Large outliers can affect parameter estimates

### Performance

- **Model selection is slow**: The `select` subcommand with CV criterion and large search space can take several minutes
- **Use BIC for speed**: BIC criterion is much faster than cross-validation
- **Parallel execution**: Currently not supported, but planned for future versions

### Interpretation

- **AIC vs. BIC**: BIC tends to select more parsimonious models; AIC may fit better
- **CV for forecasting**: Use cross-validation criterion when forecast accuracy is the primary goal
- **Diagnostics**: p-values > 0.05 in Ljung-Box tests indicate adequate fit

## Error Handling

The CLI stops with an error message on stderr and a non-zero exit code (see
[Exit codes](#exit-codes)) for common issues:

- **Insufficient data**: At least 10 observations required, more recommended (exit `3`)
- **Convergence failure**: Try different initial values or simpler models (exit `4`)
- **Invalid model specification**: Check that p, d, q, P, Q are non-negative integers (exit `2`)
- **File not found**: Verify file paths are correct (exit `3`)
- **Output not writable**: Check that the output directory exists and is writable (exit `5`)

## Getting Help

For help with a specific subcommand:

```bash
ag fit --help
ag select --help
ag forecast --help
ag sim --help
ag simulate --help
ag filter --help
ag diagnostics --help
```

For library usage and advanced features, see:
- [README.md](../README.md) - Library overview and examples
- [File Formats](file_formats.md) - CSV and JSON format specifications
- [Model Selection](model_selection.md) - Selection criteria and strategies
- [examples/](../examples/) - Complete example programs
- [CONTRIBUTING.md](../CONTRIBUTING.md) - Development guidelines

## Future Enhancements

Planned improvements for future versions:

- Custom parameter specification for simulation
- Batch processing of multiple files
- Plotting and visualization output
- Support for exogenous variables. *Where they could come from:* fafnir's
  [economic indicators](https://github.com/rtrimble13/fafnir/blob/main/doc/plans/operation-fafnir-indicators-master-roadmap.md)
  (approved 2026-12-06) can write indicators lagged to t−1 on a series' own dates, as
  known on each date, as plain CSV (`duk macro panel … --for-series DATES.csv --lag 1
  --format csv`). The intent is that arima-garch reads that file and needs no knowledge
  of fafnir. Nothing here changes until this item is taken up, and forecasting with
  these regressors is this project's work, not fafnir's.
- Parallel model selection
- Progress bars for long-running operations
