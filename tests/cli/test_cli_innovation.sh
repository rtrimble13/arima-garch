#!/usr/bin/env bash
# The model file records the innovation distribution and its degrees of
# freedom, and the commands that read a model use them (issue #169).

source "$(dirname "${BASH_SOURCE[0]}")/lib.sh" "$@"

cd "$WORK" || exit 1

expect_success "sim writes a Student-t series" sim -a 0,0,0 -g 1,1 -n 400 -s 9 --t-dist 5 -o sim.csv
cut -d, -f2 sim.csv >data.csv

expect_success "fit under Student-t" fit -d data.csv -g 1,1 --t-dist 6 -o t.json
check "the model file records Student-t" grep -q '"distribution": "Student-t"' t.json
check "the model file records df 6" grep -Eq '"df": 6(\.0)?,?$' t.json
expect_success "fit under Normal" fit -d data.csv -g 1,1 -o n.json
check "the model file records Normal" grep -q '"distribution": "Normal"' n.json

expect_success "simulate from the Student-t model" simulate -m t.json -p 1 -n 50 -s 3 -o t-paths.csv
check "simulate says it uses Student-t" grep -q 'Innovations: Student-t(df=6)' "$OUT"
expect_success "simulate from the Normal model" simulate -m n.json -p 1 -n 50 -s 3 -o n-paths.csv
check "Student-t and Normal draws differ" bash -c '! cmp -s "$1" "$2"' _ t-paths.csv n-paths.csv

expect_success "forecast from the Student-t model" forecast -m t.json -n 3 -o f.csv
check "forecast names the distribution" grep -q 'Innovations: Student-t(df=6)' "$OUT"

expect_success "filter under the model's distribution" filter -m t.json -d data.csv --out-summary own.json
check "filter uses Student-t" grep -q '"distribution": "Student-t"' own.json
expect_success "filter --t-dist 6 states the same" filter -m t.json -d data.csv --t-dist 6 --out-summary stated.json
check "the same log-likelihood as stating it" cmp -s own.json stated.json

expect_success "diagnostics under the model's distribution" diagnostics -m t.json -d data.csv
check "diagnostics names the distribution" grep -q 'Innovations: Student-t(df=6)' "$OUT"

# A file as v1.3.0 wrote it: no "innovation". It loads as Normal, with a note.
awk '/^  "innovation": \{/ { skip = 1; next } skip && /^  \},?$/ { skip = 0; next } !skip' t.json >old.json
check "the old-style file has no innovation" bash -c '! grep -q innovation old.json'
expect_success_with_note "records no innovation distribution" \
    "an old file loads as Normal, with a note (simulate)" simulate -m old.json -p 1 -n 50 -s 3 -o old-paths.csv
check "and simulates as Normal" grep -q 'Innovations: Normal' "$OUT"
expect_success_with_note "records no innovation distribution" \
    "an old file loads as Normal, with a note (forecast)" forecast -m old.json -n 3 -o old-f.csv

sed 's/"distribution": "Student-t"/"distribution": "Cauchy"/' t.json >bad.json
expect_failure 3 "an unknown distribution is refused" forecast -m bad.json -n 3
sed -E 's/"df": 6(\.0)?/"df": 2.0/' t.json >bad-df.json
expect_failure 3 "a Student-t df of 2 in the file is refused" forecast -m bad-df.json -n 3

finish
