#!/usr/bin/env bash
# `ag filter` (issue #167): new observations applied to a saved model at
# fixed parameters, from a minimal hand-written model file, with the
# filtered series and log-likelihood written at full precision.

source "$(dirname "${BASH_SOURCE[0]}")/lib.sh" "$@"

cd "$WORK" || exit 1

# The minimal model file docs/cli.md documents: spec and parameters only.
cat >model.json <<'JSON'
{
  "spec": {"arima": {"p": 0, "d": 0, "q": 0}, "garch": {"p": 1, "q": 1}},
  "parameters": {
    "arima": {"intercept": 0.0, "ar_coef": [], "ma_coef": []},
    "garch": {"omega": 0.02, "alpha_coef": [0.09], "beta_coef": [0.87]}
  }
}
JSON

expect_success "sim writes a series" sim -a 0,0,0 -g 1,1 -n 300 -s 5 -o sim.csv
cut -d, -f2 sim.csv >all.csv
{ head -n 1 all.csv; sed -n '2,181p' all.csv; } >first.csv
{ head -n 1 all.csv; sed -n '182,$p' all.csv; } >second.csv

expect_success "filter the whole series" filter -m model.json -d all.csv --normal \
    --out-series whole.csv --out-summary whole.json -o whole-model.json
check "one row per observation" test "$(($(wc -l <whole.csv) - 1))" -eq 300
check "the series file has the documented columns" \
    grep -qx 'observation,residual,variance,std_residual,loglik' whole.csv
check "the log-likelihood is reported on stdout" grep -q '^Log-likelihood: ' "$OUT"
stdout_ll="$(sed -n 's/^Log-likelihood: //p' "$OUT")"
check "the summary file carries the same log-likelihood" \
    grep -q "\"log_likelihood\": $stdout_ll" whole.json

expect_success "filter the first part" filter -m model.json -d first.csv --normal \
    --out-series part1.csv -o part1-model.json
expect_success "filter the second part from the updated model" \
    filter -m part1-model.json -d second.csv --normal --out-series part2.csv -o part2-model.json
# Rows are numbered within each call; every other column must match.
check "one call and two calls give the same rows" \
    cmp -s <(tail -n +2 whole.csv | cut -d, -f2-) \
    <({ tail -n +2 part1.csv; tail -n +2 part2.csv; } | cut -d, -f2-)
check "one call and two calls leave the same model" cmp -s whole-model.json part2-model.json

expect_success "forecast from the updated model" forecast -m whole-model.json -n 5 -o f.csv
check "the forecast file was written" test -s f.csv

expect_success "filter with a stated initial state" filter -m model.json -d all.csv \
    --t-dist 6 --initial-variance 0.5 --initial-sq-residual 0.25 --out-series init.csv
# 0.02 + 0.09 * 0.25 + 0.87 * 0.5 = 0.4775
check "the first variance is omega + alpha*e0^2 + beta*h0" \
    awk -F, 'NR == 2 { d = $3 - 0.4775; if (d < 0) d = -d; exit !(d < 1e-15) }' init.csv

# ---- Refusals ----
# A file that records no distribution is taken as Normal, and the command
# says so (issue #169); with --normal stated there is no note.
expect_success_with_note "records no innovation distribution" \
    "a model file without a distribution is taken as Normal, with a note" \
    filter -m model.json -d all.csv --out-summary unstated.json
check "it filters as Normal" grep -q '"distribution": "Normal"' unstated.json
check "the same log-likelihood as --normal" \
    bash -c 'diff <(grep log_likelihood "$1") <(grep log_likelihood "$2")' _ unstated.json whole.json
expect_failure 2 "--normal and --t-dist together" \
    filter -m model.json -d all.csv --normal --t-dist 5
expect_failure 2 "Student-t df of 2 or less" filter -m model.json -d all.csv --t-dist 2
expect_failure 2 "a non-positive initial variance" \
    filter -m model.json -d all.csv --normal --initial-variance 0
cat >arima-only.json <<'JSON'
{
  "spec": {"arima": {"p": 1, "d": 0, "q": 0}, "garch": {"p": 0, "q": 0}},
  "parameters": {
    "arima": {"intercept": 0.0, "ar_coef": [0.2], "ma_coef": []},
    "garch": {"omega": 0.0, "alpha_coef": [], "beta_coef": []}
  }
}
JSON
expect_failure 3 "an ARIMA-only model file without its variance (omega 0)" \
    filter -m arima-only.json -d all.csv --normal
sed 's/"omega": 0.0/"omega": 0.5/' arima-only.json >arima-only-var.json
expect_success "an ARIMA-only model filters with its variance" \
    filter -m arima-only-var.json -d all.csv --normal --out-series arima-only.csv
check "the ARIMA-only filter's variance is omega at every step" \
    awk -F, 'NR == 1 { for (i = 1; i <= NF; i++) if ($i == "variance") c = i; next }
             $c != 0.5 { bad = 1 } END { exit bad || !c }' arima-only.csv
expect_failure 2 "an initial variance for an ARIMA-only model" \
    filter -m arima-only-var.json -d all.csv --normal --initial-variance 1
expect_failure 3 "a missing model file" filter -m no-such.json -d all.csv --normal
expect_failure 3 "a missing data file" filter -m model.json -d no-such.csv --normal
expect_failure 5 "a series file that cannot be written" \
    filter -m model.json -d all.csv --normal --out-series no-such-dir/s.csv
expect_failure 5 "a model file that cannot be written" \
    filter -m model.json -d all.csv --normal -o no-such-dir/m.json

finish
