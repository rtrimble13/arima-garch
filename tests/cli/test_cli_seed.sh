#!/usr/bin/env bash
# Deterministic fits from the command line (issue #163): `fit` and `select`
# take --seed, a seed of 0 is refused, two runs give the same model, and the
# seed is recorded in the model file.

source "$(dirname "${BASH_SOURCE[0]}")/lib.sh" "$@"

cd "$WORK" || exit 1

expect_success "sim writes a series" sim -a 1,0,1 -g 1,1 -n 400 -s 11 -o data.csv

# The model file's metadata carries a wall-clock timestamp until issue #165;
# compare everything else.
same_model() {
    diff <(grep -v '"timestamp"' "$1") <(grep -v '"timestamp"' "$2") >/dev/null
}

expect_success "fit, first run" fit -d data.csv -a 1,0,1 -g 1,1 -o fit1.json
expect_success "fit, second run" fit -d data.csv -a 1,0,1 -g 1,1 -o fit2.json
check "two fits of the same data give the same model" same_model fit1.json fit2.json
check "the default seed (42) is recorded" grep -q '"seed": 42' fit1.json

expect_success "fit --t-dist, first run" fit -d data.csv -g 1,1 --t-dist 6 -o t1.json
expect_success "fit --t-dist, second run" fit -d data.csv -g 1,1 --t-dist 6 -o t2.json
check "two Student-t fits give the same model" same_model t1.json t2.json

expect_success "fit --seed 7" fit -d data.csv -a 1,0,1 -g 1,1 --seed 7 -o seed7.json
check "seed 7 is recorded" grep -q '"seed": 7' seed7.json
expect_success "fit --seed 7 again" fit -d data.csv -a 1,0,1 -g 1,1 --seed 7 -o seed7b.json
check "the same seed gives the same model" same_model seed7.json seed7b.json
run fit -d data.csv -a 1,0,1 -g 1,1 --seed 7
CHECKS=$((CHECKS + 1))
if grep -q '^Seed: 7$' "$OUT"; then pass "fit reports the seed"; else fail "fit reports the seed"; fi

expect_failure 2 "fit --seed 0 is refused" fit -d data.csv -g 1,1 --seed 0 -o zero.json
expect_stderr_contains "nondeterministic" "the refusal says why"
check "no model file is written for a refused seed" test ! -e zero.json
expect_failure 2 "fit --seed -1 is refused" fit -d data.csv -g 1,1 --seed -1
expect_failure 2 "fit --seed abc is refused" fit -d data.csv -g 1,1 --seed abc

select_args=(select -d data.csv --max-p 1 --max-d 0 --max-q 1 --max-garch-p 1 --max-garch-q 1)
expect_success "select, first run" "${select_args[@]}" -o sel1.json
expect_success "select, second run" "${select_args[@]}" -o sel2.json
check "two selections give the same model" same_model sel1.json sel2.json
expect_success "select --seed 5" "${select_args[@]}" --seed 5 -o sel5.json
check "select records seed 5" grep -q '"seed": 5' sel5.json
expect_failure 2 "select --seed 0 is refused" "${select_args[@]}" --seed 0

finish
