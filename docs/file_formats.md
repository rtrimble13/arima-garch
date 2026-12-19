# File Formats

This document describes the file formats used by the `arima-garch` library and CLI tool for input data and model persistence.

## CSV Files

### Input Data Format

The library and CLI tool expect time series data in CSV (Comma-Separated Values) format. The CSV parser supports several layouts. The CLI expects a header unless you
pass `--no-header`. Library callers set `CsvReaderOptions::has_header` themselves,
with no header assumed by default.

#### Simple Format (Single Column)

The simplest format is a single column of values, optionally with a header:

```csv
Value
0.0123
-0.0145
0.0201
-0.0089
0.0156
```

Or without a header, using `--no-header` in the CLI:
```csv
1.5
2.3
1.8
3.2
2.9
```

**Requirements:**
- Each row contains a single numeric value
- Values can be positive or negative
- Values can use decimal notation (e.g., `0.0123`) or scientific notation (e.g., `1.23e-2`)

#### Multi-Column Format

For multi-column CSV files, the CLI skips observation counters and infers a unique numeric measurement column, or asks for an explicit choice. See [CLI input data](cli.md#input-data-csv) for the simulation format and the `--column` option.

```csv
Date,Value,Volume
2024-01-01,0.0123,1000
2024-01-02,-0.0145,1200
2024-01-03,0.0201,1100
```

Use `--column Value` to select the measurements instead of `Volume`.

```csv
returns,volatility,other
0.012,-0.005,100
-0.005,0.003,120
0.018,0.004,110
```

Use `--column returns` to select the returns series from these numeric columns.

For library calls, the default `CsvReaderOptions` still detects the first numeric
column. Set `value_column` to a zero-based index or use `value_column_name` with a
header to choose a specific series. CLI indexes start at 1.

#### Date-Indexed Format

Time series with date or timestamp indices are supported:

```csv
Date,Returns
2024-01-01,0.0123
2024-01-02,-0.0145
2024-01-03,0.0201
```

**Requirements:**
The CLI infers Returns here as the only numeric measurement column. Dates are
not parsed. To choose Returns when other numeric columns are present, pass
`--column Returns`.

### Output Data Format

**Precision.** Every number `ag` writes to a file (forecast, simulation and diagnostics
files, and the model file) is written at full precision: the shortest decimal string
that reads back as exactly the same double, for example `0.1`, `1.2e-05` or
`0.30000000000000004`. A value read from the file is bit-for-bit the value `ag`
computed, so another tool can compare against it at any tolerance. Formatted,
rounded numbers appear only in the tables printed to the terminal. (Up to v1.3.0 the
CSV files were written at six significant digits.) In the library, `CsvWriter` writes
full precision by default; `CsvWriterOptions::precision` set to 0 or more writes that
many fixed decimals instead, for display.

**No non-finite values in a model file.** A model file never holds NaN or Inf (JSON
would write them as `null`). Saving a model with a non-finite parameter or state value
is an error that names the field, and no file is written.

#### Forecast Output

When generating forecasts with `ag forecast`, the output CSV contains:

```csv
step,mean,variance,std_dev
1,-0.02540529595889962,0.614802115052053,0.7840931800826053
2,-0.008541172288514903,0.5725819003721627,0.7566914168749126
3,-0.007980521992418822,0.53534481393485,0.7316726139024543
```

**Columns:**
- `step`: Forecast horizon (1, 2, 3, ...)
- `mean`: Mean forecast (conditional expectation)
- `variance`: Forecast variance (conditional variance)
- `std_dev`: Standard deviation (square root of variance)

#### Simulation Output (Simple)

When using `ag sim`, the output contains simulated returns and volatilities:

```csv
observation,return,volatility
1,-0.23344472534848942,0.42426406871192834
2,0.09482485986813058,0.4104261736041003
3,0.23556408464242273,0.39706097783457256
```

**Columns:**
- `observation`: Time index (1, 2, 3, ...)
- `return`: Simulated return value
- `volatility`: Simulated conditional volatility (standard deviation)

#### Filtered Series Output

`ag filter --out-series` writes one row per observation that produced an innovation:

```csv
observation,residual,variance,std_residual,loglik
1,-0.30553139713002725,0.4549999999999996,-0.45294987868228864,-0.6277913994882289
2,-0.4502813540680978,0.42425144911690005,-0.6913091357830788,-0.7291782142337064
```

**Columns:**
- `observation`: 1-based row of the observation in the input data file (a fresh d > 0
  model produces no row for the first d observations)
- `residual`: εₜ, the innovation (on the differenced scale when d > 0)
- `variance`: hₜ, the conditional variance
- `std_residual`: εₜ / √hₜ
- `loglik`: the observation's term of the log-likelihood; the terms sum to the reported
  log-likelihood

`ag filter --out-summary` writes:

```json
{
  "df": null,
  "distribution": "Normal",
  "log_likelihood": -227.72579104708325,
  "observations": 300,
  "observations_filtered": 300
}
```

#### Simulation Output (Multiple Paths)

When using `ag simulate` with multiple paths:

```csv
path,observation,return,volatility
1,1,0.0156,0.0098
1,2,-0.0089,0.0102
1,3,0.0234,0.0105
2,1,0.0143,0.0097
2,2,-0.0067,0.0099
2,3,0.0198,0.0103
```

**Columns:**
- `path`: Path number (1, 2, 3, ...)
- `observation`: Time index within path
- `return`: Simulated return value
- `volatility`: Simulated conditional volatility

### CSV Reading Options

When using the library API, you can customize CSV reading behavior:

```cpp
ag::io::CsvReaderOptions options;
options.has_header = true;      // Skip first row as header
options.value_column = 1;       // Use second column (0-indexed)
options.delimiter = ',';         // Use comma as separator

auto result = ag::io::CsvReader::read("data.csv", options);
```

### Data Requirements

**Minimum Size:**
- At least 10 observations required for model fitting
- Recommended: 100-200+ observations for reliable parameter estimation
- More data generally improves estimation quality

**Data Characteristics:**
- Values should be returns or differences (not prices/levels for ARIMA models with d=0)
- For non-stationary data, use differencing (d > 0) or transform data beforehand
- Missing values are not supported; data must be complete
- Extreme outliers can affect parameter estimates

## Model Files (JSON)

### Overview

Fitted models are saved in JSON format, which enables:
- **Persistence**: Save fitted models for later use
- **Reproducibility**: Exact parameter values are preserved
- **Portability**: JSON is human-readable and language-agnostic
- **Versioning**: Track model versions and metadata

### Model JSON Schema

The model JSON file has the following structure:

```json
{
  "metadata": {
    "model_type": "ArimaGarch",
    "seed": 42,
    "version": "0.1.0"
  },
  "spec": {
    "arima": {
      "p": 1,
      "d": 1,
      "q": 1
    },
    "garch": {
      "p": 1,
      "q": 1
    }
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
  "state": {
    "arima": {
      "observation_history": [1.2, 1.5, 1.3],
      "residual_history": [0.1, -0.05, 0.15],
      "differenced_series": [0.3, -0.2],
      "initialized": true
    },
    "garch": {
      "variance_history": [0.01, 0.012, 0.011],
      "squared_residual_history": [0.0001, 0.00015, 0.0001],
      "initial_variance": 0.01,
      "initialized": true
    }
  },
  "innovation": {
    "distribution": "Student-t",
    "df": 6.0
  }
}
```

### Field Descriptions

#### `metadata` (object)

Contains information about when and how the model was created.

- **`timestamp`** (string, optional, off by default): ISO 8601 UTC time the model was
  saved
  - Format: `YYYY-MM-DDTHH:MM:SSZ`
  - Example: `"2024-01-15T10:30:00Z"`
  - Written only when asked for (`ag fit --timestamp`, `ag select --timestamp`, or
    `ModelMetadata::stampCurrentTime()` in the library). Without it, saving the same
    model twice gives the same bytes, so a model file can be compared, hashed or
    committed. Files written by v1.3.0 and earlier always carry it; the reader accepts
    files with or without it.

- **`version`** (string): Library version used to create the model
  - Format: Semantic versioning (MAJOR.MINOR.PATCH)
  - Example: `"0.1.0"`
  - Used for compatibility checking

- **`model_type`** (string): Type of model
  - Currently always `"ArimaGarch"`
  - Reserved for future model types

- **`seed`** (integer, ≥ 1, optional): Seed of the optimizer's random restarts in
  the fit that produced the model
  - Written by `ag fit` and `ag select`: the value of `--seed`, `42` by default
  - Fits are deterministic: the same data, specification, options and seed give
    the same parameters to the last bit, so this field is what a caller needs to
    reproduce the fit
  - Absent from files written before it existed, and from models that were not
    produced by a fit; the reader accepts files with or without it

#### `spec` (object)

Defines the model structure and orders.

##### `spec.arima` (object)

ARIMA model specification:

- **`p`** (integer, ≥ 0): Autoregressive (AR) order
  - Number of AR terms in the model
  - Example: `p=1` means AR(1) term: φ₁ × yₜ₋₁

- **`d`** (integer, ≥ 0): Differencing order
  - Number of times the series is differenced
  - `d=0`: No differencing (stationary series)
  - `d=1`: First differences (removes linear trend)
  - `d=2`: Second differences (removes quadratic trend)

- **`q`** (integer, ≥ 0): Moving average (MA) order
  - Number of MA terms in the model
  - Example: `q=1` means MA(1) term: θ₁ × εₜ₋₁

##### `spec.garch` (object)

GARCH model specification:

- **`p`** (integer, ≥ 1): GARCH order
  - Number of lagged conditional variance terms
  - Example: `p=1` means GARCH(1) term: β₁ × hₜ₋₁

- **`q`** (integer, ≥ 1): ARCH order
  - Number of lagged squared residual terms
  - Example: `q=1` means ARCH(1) term: α₁ × ε²ₜ₋₁

**Note:** Both GARCH p and q must be at least 1 for a valid GARCH model.

#### `parameters` (object)

Contains all fitted parameter values.

##### `parameters.arima` (object)

ARIMA model parameters:

- **`intercept`** (number): Constant term in the mean equation
  - Also called the drift or mean level
  - Represents the long-run mean (when appropriately scaled)

- **`ar_coef`** (array of numbers): Autoregressive coefficients [φ₁, φ₂, ..., φₚ]
  - Length must equal `spec.arima.p`
  - Each coefficient represents the impact of past values
  - Stationarity requires roots of AR polynomial outside unit circle

- **`ma_coef`** (array of numbers): Moving average coefficients [θ₁, θ₂, ..., θ_q]
  - Length must equal `spec.arima.q`
  - Each coefficient represents the impact of past errors
  - Invertibility requires roots of MA polynomial outside unit circle

##### `parameters.garch` (object)

GARCH model parameters:

- **`omega`** (number, > 0): Constant term in variance equation
  - Also written as ω or α₀
  - Represents the baseline variance level
  - Must be positive for positive variance
  - For an ARIMA-only model (GARCH(0,0)) it is the constant variance hₜ = ω, which
    `ag fit` sets to the residual variance Σεₜ²/m over the m residuals after
    differencing. `forecast`, `simulate` and `filter` use it. A file with ω ≤ 0 for an
    ARIMA-only model (written before this was fixed) is refused on loading: refit it.

- **`alpha_coef`** (array of numbers): ARCH coefficients [α₁, α₂, ..., α_q]
  - Length must equal `spec.garch.q`
  - Captures the impact of past squared residuals
  - Must be non-negative for positive variance

- **`beta_coef`** (array of numbers): GARCH coefficients [β₁, β₂, ..., βₚ]
  - Length must equal `spec.garch.p`
  - Captures the persistence of volatility
  - Must be non-negative for positive variance

**Stationarity Constraint:**
The sum α₁ + α₂ + ... + α_q + β₁ + β₂ + ... + βₚ must be < 1 for variance stationarity.

#### `innovation` (object, optional)

The innovation distribution the model was fitted under. `ag fit` and `ag select` write it.

- **`distribution`** (string): `"Normal"` or `"Student-t"`
- **`df`** (number, > 2): Degrees of freedom; present only for `"Student-t"`. This is the
  unit-variance Student-t that the fit's likelihood uses.

`ag simulate` draws its innovations from it, `ag diagnostics` tests under it (bootstrapped
p-values for a Student-t with df < 30, as in `ag fit`'s report), `ag filter` evaluates its
log-likelihood under it unless `--normal` or `--t-dist` says otherwise, and `ag forecast`
prints it (its mean and variance forecasts do not depend on it). A file without the field,
as v1.3.0 and earlier wrote them or as written by hand, loads as Normal. The command says
so on stderr, except `ag filter` when the distribution is given on its command line.

#### `state` (object, optional)

Contains the model's internal state for sequential forecasting. This allows the model to continue from where it left off when processing additional data.

A file without `state` loads with a fresh state: pre-sample observations and residuals
0, pre-sample conditional variances equal to the unconditional variance, pre-sample
squared residuals 0. A file written by hand to filter at given parameters needs only
`spec` and `parameters` (see `ag filter` in [cli.md](cli.md)).

##### `state.arima` (object)

ARIMA model state:

- **`observation_history`** (array of numbers): Recent observed values
  - Length up to `max(p, q)`
  - Most recent observation is last in array

- **`residual_history`** (array of numbers): Recent residuals (errors)
  - Length up to `q`
  - Most recent residual is last in array

- **`differenced_series`** (array of numbers): Differenced values (if d > 0)
  - Used to maintain differencing state
  - Empty if `d = 0`

- **`initialized`** (boolean): Whether the model has been initialized with data

##### `state.garch` (object)

GARCH model state:

- **`variance_history`** (array of numbers): Recent conditional variances
  - Length up to `p`
  - Most recent variance is last in array

- **`squared_residual_history`** (array of numbers): Recent squared residuals
  - Length up to `q`
  - Most recent squared residual is last in array

- **`initial_variance`** (number, > 0): Initial variance estimate
  - Used as starting value for variance recursion
  - For an ARIMA-only model, the constant variance (equal to `garch.omega`)

- **`initialized`** (boolean): Whether the model has been initialized with data

### Versioning Strategy

The library uses semantic versioning (MAJOR.MINOR.PATCH) in the model JSON:

- **MAJOR**: Incremented for breaking changes to JSON schema
  - Models from different major versions may not be compatible
  - Example: Changing field names or structure

- **MINOR**: Incremented for new features that maintain backward compatibility
  - Models from older minor versions can be loaded by newer versions
  - Example: Adding optional fields

- **PATCH**: Incremented for bug fixes and patches
  - No schema changes, only implementation fixes

**Compatibility Guidelines:**
- The library will attempt to load models with the same major version
- A warning may be issued if minor versions differ
- Models from future versions may not load in older library versions
- Always save the library version when creating derived results

### Creating and Modifying Model JSON

While model JSON files are typically created by the CLI or library, you can also create or modify them manually.

**Example: Creating a Model JSON from Scratch**

```json
{
  "metadata": {
    "version": "0.1.0",
    "model_type": "ArimaGarch"
  },
  "spec": {
    "arima": {"p": 1, "d": 0, "q": 1},
    "garch": {"p": 1, "q": 1}
  },
  "parameters": {
    "arima": {
      "intercept": 0.0,
      "ar_coef": [0.5],
      "ma_coef": [0.3]
    },
    "garch": {
      "omega": 0.01,
      "alpha_coef": [0.1],
      "beta_coef": [0.85]
    }
  },
  "state": {
    "arima": {
      "observation_history": [],
      "residual_history": [],
      "differenced_series": [],
      "initialized": false
    },
    "garch": {
      "variance_history": [],
      "squared_residual_history": [],
      "initial_variance": 0.01,
      "initialized": false
    }
  }
}
```

**Validation Rules:**
- Array lengths must match specification orders
- GARCH parameters must be non-negative
- Sum of GARCH α and β coefficients should be < 1
- Initial variance must be positive
- All required fields must be present

### Using Model JSON Files

**Loading a Model:**
```bash
# Generate forecasts from saved model
ag forecast -m model.json -n 10 -o forecasts.csv

# Simulate from saved model
ag simulate -m model.json -p 5 -n 1000 -o simulations.csv

# Run diagnostics on saved model
ag diagnostics -m model.json -d original_data.csv
```

**Saving a Model:**
```bash
# Save model after fitting
ag fit -d data.csv -a 1,1,1 -g 1,1 -o model.json

# Save model after selection
ag select -d data.csv --max-p 2 --max-q 2 -o best_model.json
```

## Diagnostics Files (JSON)

### Overview

Diagnostic test results can be saved to JSON format for further analysis or reporting.

### Diagnostics JSON Schema

`ag diagnostics -o` writes exactly these keys. A test
(`tests/unit/test_diagnostics_file_schema.cpp`) parses the example below and a
file written by `ag diagnostics`, and fails if their keys differ, so update both
together.

```json
{
  "ljung_box_residuals": {
    "statistic": 15.234,
    "p_value": 0.123,
    "dof": 7,
    "lags": 10
  },
  "ljung_box_squared": {
    "statistic": 8.456,
    "p_value": 0.567,
    "dof": 7,
    "lags": 10
  },
  "jarque_bera": {
    "statistic": 2.345,
    "p_value": 0.309
  },
  "adf": {
    "statistic": -12.345,
    "p_value": 0.001,
    "lags": 2,
    "critical_value_1pct": -3.45,
    "critical_value_5pct": -2.87,
    "critical_value_10pct": -2.57
  }
}
```

The file carries no wall-clock time and no other metadata, so the same model
and data always write the same bytes (as for model files since #165).

### Field Descriptions

#### Ljung-Box Test Results

Tests for autocorrelation, both on the standardized residuals zₜ = εₜ/√hₜ.
`ljung_box_residuals` tests zₜ (mean equation adequacy); `ljung_box_squared` tests zₜ²
(ARCH effects the variance equation left: the Li–Mak test). After a GARCH fit the raw
residuals εₜ are heteroskedastic by construction, so a test on εₜ² would detect the
volatility clustering the model has already captured. For an ARIMA-only model hₜ is
constant, and the statistics equal those on εₜ. (Before #170 both tests ran on εₜ.)

- **`statistic`** (number): Test statistic value
- **`p_value`** (number): p-value for the test
  - Values > 0.05 suggest adequate fit (no significant autocorrelation)
  - Values ≤ 0.05 suggest model inadequacy (significant autocorrelation remains)
- **`dof`** (integer): Degrees of freedom of the χ² reference distribution. Each test
  subtracts the parameters of the equation it checks:
  - `ljung_box_residuals`: `lags − (p + q)`, the ARMA orders (Box and Pierce 1970;
    Ljung and Box 1978)
  - `ljung_box_squared`: `lags − (P + Q)`, the GARCH orders (Li and Mak 1994, as
    commonly applied, for example by R's `rugarch`); for an ARIMA-only model that is
    `lags`, as in the McLeod–Li (1983) test
- **`lags`** (integer): Number of lags tested

#### Jarque-Bera Test (`jarque_bera`)

Tests for normality of standardized residuals.

- **`statistic`** (number): Test statistic value
- **`p_value`** (number): p-value for the test
  - Values > 0.05 suggest residuals are approximately normal
  - Values ≤ 0.05 suggest non-normal residuals (fat tails, skewness)

#### Augmented Dickey-Fuller Test (`adf`)

Tests the residuals for a unit root, with a constant and automatic lag
selection. A statistic below a critical value rejects the unit root at that
level (the residuals look stationary).

- **`statistic`** (number): ADF t-statistic
- **`p_value`** (number): Approximate p-value
- **`lags`** (integer): Number of lagged differences selected
- **`critical_value_1pct`**, **`critical_value_5pct`**, **`critical_value_10pct`**
  (number): MacKinnon critical values at 1%, 5% and 10%

### Using Diagnostics Files

```bash
# Save diagnostics to JSON
ag diagnostics -m model.json -d data.csv -o diagnostics.json

# View diagnostics (prints to console)
ag diagnostics -m model.json -d data.csv
```

## Common File Workflows

### Workflow 1: Data Preparation

```bash
# Prepare your data as CSV
echo "returns" > data.csv
echo "0.012" >> data.csv
echo "-0.005" >> data.csv
echo "0.018" >> data.csv
# ... add more data points

# Verify your data format
head -n 5 data.csv
```

### Workflow 2: Model Fitting and Persistence

```bash
# Fit model and save
ag fit -d data.csv -a 1,1,1 -g 1,1 -o model.json

# Use saved model for forecasting
ag forecast -m model.json -n 20 -o forecasts.csv

# Verify forecasts
head -n 5 forecasts.csv
```

### Workflow 3: Model Selection and Analysis

```bash
# Select best model
ag select -d data.csv --max-p 2 --max-q 2 -c BIC -o best_model.json

# Run diagnostics
ag diagnostics -m best_model.json -d data.csv -o diagnostics.json

# Generate forecasts
ag forecast -m best_model.json -n 10 -o forecasts.csv
```

### Workflow 4: Simulation and Validation

```bash
# Fit model to real data
ag fit -d real_data.csv -a 1,0,1 -g 1,1 -o fitted_model.json

# Generate simulation paths
ag simulate -m fitted_model.json -p 100 -n 252 -o simulations.csv --stats

# Analyze simulations with external tools
# python analyze_simulations.py simulations.csv
```

## Best Practices

### Data Files
- Always include headers in your CSV files for clarity
- Use descriptive column names (e.g., "returns", "log_returns")
- Keep one value per row; avoid manual line breaks
- Check for missing values before analysis (library doesn't support missing data)
- Save data with sufficient precision (at least 6 decimal places for returns; full
  precision if results are to be compared with another tool)

### Model Files
- Always save fitted models with descriptive filenames
- Include date or version in filename (e.g., `model_2024-01-15.json`)
- Store models under version control for reproducibility
- Document the data used to fit each model
- Keep a log of model selection results for comparison

### File Organization
```
project/
├── data/
│   ├── raw/
│   │   └── market_returns.csv
│   └── processed/
│       └── stationary_returns.csv
├── models/
│   ├── model_v1_2024-01-15.json
│   └── model_v2_2024-01-20.json
├── forecasts/
│   ├── forecast_2024-01-15.csv
│   └── forecast_2024-01-20.csv
└── diagnostics/
    └── diagnostics_v2.json
```

## Troubleshooting

### Common CSV Issues

**Problem:** "Failed to parse CSV"
- **Solution:** Check for non-numeric values, ensure proper delimiters

**Problem:** "Insufficient data"
- **Solution:** Ensure at least 10 observations (preferably 100+)

**Problem:** "Could not read file"
- **Solution:** Verify file path and permissions

### Common JSON Issues

**Problem:** "JSON parse error"
- **Solution:** Validate JSON syntax with a JSON validator

**Problem:** "Version mismatch"
- **Solution:** Check model version vs. library version

**Problem:** "Parameter array size mismatch"
- **Solution:** Ensure array lengths match model specification orders

## References

- [CLI Documentation](cli.md) - Command-line interface usage
- [Model Selection](model_selection.md) - Model selection strategies
- [Parameter Constraints](parameter_constraints.md) - Parameter validation rules
- [README](../README.md) - Library overview and examples
