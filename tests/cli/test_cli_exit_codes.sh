#!/usr/bin/env bash
# Exit codes and output streams of the `ag` CLI (issue #162, docs/cli.md
# "Exit codes"): 0 success, 1 unexpected error, 2 usage, 3 input unreadable
# or invalid, 4 estimation failed, 5 output could not be written. Errors go to
# stderr, never to stdout.

source "$(dirname "${BASH_SOURCE[0]}")/lib.sh" "$@"

cd "$WORK" || exit 1

# ---- Inputs -----------------------------------------------------------------
expect_success "sim writes a series" sim -a 1,0,0 -g 1,1 -n 300 -s 7 -o data.csv
expect_success "fit saves a model" fit -d data.csv -a 1,0,0 -g 1,1 -o model.json
check "model file was written" test -s model.json
expect_success "forecast writes a file" forecast -m model.json -n 5 -o forecast.csv
check "forecast file was written" test -s forecast.csv
expect_success "simulate writes a file" simulate -m model.json -p 2 -n 20 -o paths.csv
expect_success "diagnostics writes a file" diagnostics -m model.json -d data.csv -o diag.json
expect_success "--version" --version
expect_success "--help" --help

# ---- 2: usage ---------------------------------------------------------------
expect_failure 2 "fit without --data" fit -a 1,0,0
expect_failure 2 "unknown option" fit -d data.csv -g 1,1 --no-such-option
expect_failure 2 "fit without --arima or --garch" fit -d data.csv
expect_stderr_contains "Must specify at least --arima or --garch" "the usage error names the problem"
expect_failure 2 "malformed ARIMA order" fit -d data.csv -a 1,x
expect_failure 2 "negative ARIMA order" fit -d data.csv -a -1,0,0
expect_failure 2 "unknown selection criterion is refused, not read as BIC" \
    select -d data.csv -c FOO
expect_failure 2 "Student-t df the engine rejects" fit -d data.csv -g 1,1 --t-dist 1.5
expect_failure 2 "Student-t df of exactly 2 is refused" fit -d data.csv -g 1,1 --t-dist 2
expect_failure 2 "sim refuses Student-t df of 2 or less" sim -a 0,0,0 -g 1,1 -n 10 -o t.csv --t-dist 2
for cmd in fit sim; do
    expect_success "$cmd --help" "$cmd" --help
    check "$cmd's --t-dist help names no default the engine refuses (#171)" \
        bash -c '! grep -q "default: 2" "$1" && grep -q -- "--t-dist" "$1"' _ "$OUT"
done
expect_failure 2 "zero forecast horizon" forecast -m model.json -n 0
expect_failure 2 "zero simulation paths" simulate -m model.json -p 0 -o paths0.csv

# ---- 3: input unreadable or invalid -----------------------------------------
expect_failure 3 "missing data file" fit -d no-such-file.csv -g 1,1
expect_stderr_contains "no-such-file.csv" "the input error names the file"
expect_failure 3 "missing model file" forecast -m no-such-model.json
printf '{not json' >bad.json
expect_failure 3 "malformed model file" forecast -m bad.json
printf '{"spec": {"arima": {"p": 1, "d": 0, "q": 0}}}' >incomplete.json
expect_failure 3 "model file missing required fields" simulate -m incomplete.json -o x.csv
{
    echo "x"
    for i in $(seq 1 40); do echo "0.0$((i % 10))"; done
    echo "inf"
} >nonfinite.csv
expect_failure 3 "non-finite data" fit -d nonfinite.csv -g 1,1
printf 'x\n0.1\n0.2\n0.3\n' >tooshort.csv
expect_failure 3 "too few observations" fit -d tooshort.csv -g 1,1
expect_failure 3 "too few observations for diagnostics" \
    diagnostics -m model.json -d tooshort.csv

# ---- 4: estimation failed ---------------------------------------------------
{
    echo "x"
    for i in $(seq 1 12); do echo "0.0$((i * 7 % 10))"; done
} >short.csv
expect_failure 4 "estimator cannot initialise after differencing" fit -d short.csv -a 1,3,1
expect_stderr_contains "Optimization failed" "the estimation error says so"
# Values near 1e308: the likelihood is not finite at the start (issue #179).
awk 'BEGIN { print "value"; for (i = 1; i <= 300; i++) printf "%.17g\n", 1e308 * (0.5 + (i * 7919 % 1000) / 2000) }' >big.csv
expect_failure 4 "a fit whose likelihood is not finite is a failure, not converged" \
    fit -d big.csv -a 0,0,0 -g 1,1 -o big-model.json
expect_stderr_contains "not finite" "the estimation error says why"
check "no model file is written for a failed fit" test ! -e big-model.json

# ---- 5: output could not be written -----------------------------------------
expect_failure 5 "model file in a missing directory" \
    fit -d data.csv -a 1,0,0 -g 1,1 -o no-such-dir/model.json
expect_failure 5 "select's model file in a missing directory" \
    select -d data.csv --max-p 0 --max-d 0 --max-q 0 -o no-such-dir/model.json
expect_failure 5 "forecast file in a missing directory" \
    forecast -m model.json -o no-such-dir/forecast.csv
expect_failure 5 "sim file in a missing directory" \
    sim -a 1,0,0 -g 1,1 -n 50 -o no-such-dir/data.csv
expect_failure 5 "simulate file in a missing directory" \
    simulate -m model.json -o no-such-dir/paths.csv
expect_failure 5 "diagnostics file in a missing directory" \
    diagnostics -m model.json -d data.csv -o no-such-dir/diag.json
if [[ -w /dev/full ]]; then
    # /dev/full opens, but every write fails: the failure only shows when the
    # stream is flushed and closed.
    expect_failure 5 "model file that cannot be written" \
        fit -d data.csv -a 1,0,0 -g 1,1 -o /dev/full
    expect_failure 5 "forecast file that cannot be written" forecast -m model.json -o /dev/full
    expect_failure 5 "sim file that cannot be written" sim -a 1,0,0 -g 1,1 -n 50 -o /dev/full
    expect_failure 5 "simulate file that cannot be written" simulate -m model.json -o /dev/full
    expect_failure 5 "diagnostics file that cannot be written" \
        diagnostics -m model.json -d data.csv -o /dev/full
fi

finish
