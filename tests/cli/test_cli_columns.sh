#!/usr/bin/env bash
# Verify the value series accepted by every data-taking command (issue #178).
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh" "$@"
cd "$WORK" || exit 1

same_file() {
    test -s "$1" && test -s "$2" && cmp -s "$1" "$2"
}

expect_success "sim writes observation, return and volatility" sim -a 0,0,0 -g 1,1 -n 500 -s 11 -o sim.csv
cut -d, -f2 sim.csv >measured.csv
{ echo "row_id,return"; tail -n +2 sim.csv | cut -d, -f1,2; } >generic.csv
tail -n +2 generic.csv >headerless.csv
{ echo "observation,1"; tail -n +2 generic.csv; } >numeric-header.csv
{ echo "observation,return"; tail -n +2 sim.csv | awk -F, '{ print $1 + 100 "," $2 }'; } >named.csv
{ echo "value,alternate"; tail -n +2 sim.csv | cut -d, -f2,3; } >ambiguous.csv
{ echo "observation"; tail -n +2 sim.csv | cut -d, -f1; } >counter.csv

fit=(fit -a 0,0,0 -g 1,1 --seed 42)
expect_success "fit return-only file" "${fit[@]}" -d measured.csv -o measured.json
expect_success "fit simulator output automatically" "${fit[@]}" -d sim.csv -o automatic.json
check "automatic fit uses return" same_file measured.json automatic.json
expect_success "fit simulator output by exact name" "${fit[@]}" -d sim.csv --column return -o named-fit.json
check "explicit name uses the intended series" same_file measured.json named-fit.json
expect_success "fit simulator output by 1-based index" "${fit[@]}" -d sim.csv --column 2 -o index-fit.json
check "explicit index uses the intended series" same_file measured.json index-fit.json
expect_success "fit generic sequence automatically" "${fit[@]}" -d generic.csv -o generic-fit.json
check "skip a leading sequence under a generic label" same_file measured.json generic-fit.json
expect_success "fit headerless sequence automatically" "${fit[@]}" -d headerless.csv --no-header -o headerless-fit.json
check "skip a leading sequence without a header" same_file measured.json headerless-fit.json
expect_success "fit skips a named observation column independently of its values" "${fit[@]}" -d named.csv -o nonseq-fit.json
check "observation name excluded even for nonsequential values" same_file measured.json nonseq-fit.json

select_args=(select --max-p 0 --max-d 0 --max-q 0 --max-garch-p 1 --max-garch-q 1 --seed 42)
expect_success "select accepts an explicit column" "${select_args[@]}" -d ambiguous.csv --column value -o selected.json
expect_success "select accepts simulator output automatically" "${select_args[@]}" -d sim.csv -o auto-selected.json
check "explicit and automatic selection use the same series" same_file selected.json auto-selected.json

expect_success "diagnostics accepts an explicit column" diagnostics -m measured.json -d ambiguous.csv --column 1 -o diag-explicit.json
expect_success "diagnostics accepts simulator output automatically" diagnostics -m measured.json -d sim.csv -o diag-auto.json
check "explicit and automatic diagnostics use the same series" same_file diag-explicit.json diag-auto.json

expect_success "filter accepts an explicit column" filter -m measured.json --normal -d ambiguous.csv --column value --out-series filter-explicit.csv
expect_success "filter accepts simulator output automatically" filter -m measured.json --normal -d sim.csv --out-series filter-auto.csv
check "explicit and automatic filtering use the same series" same_file filter-explicit.csv filter-auto.csv

expect_failure 3 "fit rejects a counter-only CSV in automatic mode" "${fit[@]}" -d counter.csv
expect_stderr_contains "observation" "the refusal names the column"
expect_failure 3 "fit rejects ambiguous input" "${fit[@]}" -d ambiguous.csv
expect_stderr_contains "'value', 'alternate'" "the refusal lists both columns"
expect_failure 3 "select rejects ambiguous input" "${select_args[@]}" -d ambiguous.csv
expect_failure 3 "diagnostics rejects ambiguous input" diagnostics -m measured.json -d ambiguous.csv
expect_failure 3 "filter rejects ambiguous input" filter -m measured.json --normal -d ambiguous.csv
expect_failure 3 "an unknown header is invalid input" "${fit[@]}" -d sim.csv --column missing
expect_stderr_contains "'return'" "unknown header diagnostics include available columns"
expect_failure 3 "bare numeric selection refuses a conflicting numeric header" "${fit[@]}" -d numeric-header.csv --column 1
expect_stderr_contains "name:1" "the refusal explains how to select the numeric header"
expect_stderr_contains "index:1" "the refusal explains how to select the first position"
expect_success "explicit numeric header selects its named measurements" "${fit[@]}" -d numeric-header.csv --column name:1 -o numeric-name.json
check "numeric header name uses the measured series" same_file measured.json numeric-name.json
expect_success "explicit positional override can choose the counter" "${fit[@]}" -d numeric-header.csv --column index:1 -o numeric-position.json
expect_success "explicit counter-only reference" "${fit[@]}" -d counter.csv --column index:1 -o counter-model.json
check "numeric position intentionally uses the counter series" same_file counter-model.json numeric-position.json
expect_failure 2 "index zero is an invalid argument" "${fit[@]}" -d sim.csv --column 0
expect_failure 2 "headerless input requires a numeric selector" "${fit[@]}" -d headerless.csv --no-header --column return

finish
