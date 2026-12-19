#!/usr/bin/env bash
# The model file carries no wall-clock time by default (issue #165): saving
# the same model twice gives the same bytes; --timestamp adds the time for
# users who want it; files with a timestamp (as v1.3.0 wrote them) still load.

source "$(dirname "${BASH_SOURCE[0]}")/lib.sh" "$@"

cd "$WORK" || exit 1

expect_success "sim writes a series" sim -a 0,0,0 -g 1,1 -n 300 -s 3 -o sim.csv
cut -d, -f2 sim.csv >data.csv

expect_success "fit, first run" fit -d data.csv -g 1,1 -o a.json
# A second apart at least once, so a timestamp with one-second resolution
# would differ if it were written.
sleep 1
expect_success "fit, second run" fit -d data.csv -g 1,1 -o b.json
check "the two model files are byte-identical" cmp -s a.json b.json
check "the model file has no timestamp" bash -c '! grep -q "\"timestamp\"" a.json'

# --no-diagnostics skips the tests and changes nothing in the model (#168).
expect_success "fit --no-diagnostics" fit -d data.csv -g 1,1 --no-diagnostics -o nodiag.json
check "--no-diagnostics writes the same model file" cmp -s a.json nodiag.json
check "the report says the diagnostics were not run" grep -q "NOT RUN" "$OUT"
check "the report shows no diagnostic test" bash -c '! grep -q "Ljung-Box" "$1"' _ "$OUT"
expect_success "fit --t-dist 6 --no-diagnostics" fit -d data.csv -g 1,1 --t-dist 6 --no-diagnostics -o t-nodiag.json
expect_success "fit --t-dist 6" fit -d data.csv -g 1,1 --t-dist 6 -o t-diag.json
check "--no-diagnostics writes the same Student-t model file" cmp -s t-diag.json t-nodiag.json

expect_success "select, first run" select -d data.csv --max-p 1 --max-d 0 --max-q 0 -o s1.json
expect_success "select, second run" select -d data.csv --max-p 1 --max-d 0 --max-q 0 -o s2.json
check "the two selected model files are byte-identical" cmp -s s1.json s2.json
check "the selected model file has no timestamp" bash -c '! grep -q "\"timestamp\"" s1.json'

expect_success "fit --timestamp" fit -d data.csv -g 1,1 --timestamp -o stamped.json
check "--timestamp writes an ISO 8601 UTC time" \
    grep -Eq '"timestamp": "[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z"' stamped.json
check "--timestamp changes nothing else" \
    diff <(grep -v '"timestamp"' stamped.json) <(grep -v '"timestamp"' a.json)
expect_success "select --timestamp" select -d data.csv --max-p 0 --max-d 0 --max-q 0 \
    --timestamp -o sstamped.json
check "select --timestamp writes a time" grep -q '"timestamp"' sstamped.json

# A file as v1.3.0 wrote it: the same layout with a timestamp in metadata.
sed 's/"metadata": {/"metadata": {\n    "timestamp": "2026-06-17T12:00:00Z",/' a.json >v130.json
check "the v1.3.0-style file has a timestamp" grep -q '"timestamp"' v130.json
expect_success "a file with a timestamp loads (forecast)" forecast -m v130.json -n 3 -o f130.csv
expect_success "a file without a timestamp loads (forecast)" forecast -m a.json -n 3 -o f.csv
check "both give the same forecasts" cmp -s f130.csv f.csv

finish
