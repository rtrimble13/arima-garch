#!/usr/bin/env bash
# Shared helpers for the CLI tests in this directory. Each test script is run
# by ctest as `bash <script> <path-to-ag>` (tests/CMakeLists.txt), sources this
# file, calls the helpers, and ends with `finish`.

set -u

if [[ $# -lt 1 || ! -x "$1" ]]; then
    echo "usage: $0 <path-to-ag>" >&2
    exit 2
fi
# Absolute, so a test may cd into its scratch directory.
AG="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"

FAILURES=0
CHECKS=0
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

STATUS=0
OUT="$WORK/.stdout"
ERR="$WORK/.stderr"

# run ARGS... : run ag, capturing its exit status, stdout and stderr.
run() {
    "$AG" "$@" >"$OUT" 2>"$ERR"
    STATUS=$?
}

fail() {
    FAILURES=$((FAILURES + 1))
    echo "FAIL: $*"
    echo "  stdout (head):"
    head -n 5 "$OUT" | sed 's/^/    /'
    echo "  stderr (head):"
    head -n 5 "$ERR" | sed 's/^/    /'
}

pass() {
    echo "ok:   $*"
}

# expect_success DESC ARGS... : exit 0 and nothing on stderr.
expect_success() {
    local desc="$1"
    shift
    CHECKS=$((CHECKS + 1))
    run "$@"
    if [[ $STATUS -ne 0 ]]; then
        fail "$desc: expected exit 0, got $STATUS"
    elif [[ -s "$ERR" ]]; then
        fail "$desc: exit 0 but stderr is not empty"
    else
        pass "$desc"
    fi
}

# expect_success_with_note TEXT DESC ARGS... : exit 0, and stderr carries a
# note that contains TEXT (and no error).
expect_success_with_note() {
    local text="$1"
    local desc="$2"
    shift 2
    CHECKS=$((CHECKS + 1))
    run "$@"
    if [[ $STATUS -ne 0 ]]; then
        fail "$desc: expected exit 0, got $STATUS"
    elif ! grep -qF -- "$text" "$ERR"; then
        fail "$desc: stderr does not contain '$text'"
    elif grep -qi "error" "$ERR"; then
        fail "$desc: an error was written to stderr"
    else
        pass "$desc"
    fi
}

# expect_failure CODE DESC ARGS... : exit CODE, an error message on stderr,
# and no error message on stdout.
expect_failure() {
    local code="$1"
    local desc="$2"
    shift 2
    CHECKS=$((CHECKS + 1))
    run "$@"
    if [[ $STATUS -ne $code ]]; then
        fail "$desc: expected exit $code, got $STATUS"
    elif [[ ! -s "$ERR" ]]; then
        fail "$desc: exit $code but nothing on stderr"
    elif grep -qi "error" "$OUT"; then
        fail "$desc: an error message was written to stdout"
    else
        pass "$desc (exit $code)"
    fi
}

# expect_stderr_contains TEXT DESC : the last run's stderr contains TEXT.
expect_stderr_contains() {
    CHECKS=$((CHECKS + 1))
    if grep -qF -- "$1" "$ERR"; then
        pass "$2"
    else
        fail "$2: stderr does not contain '$1'"
    fi
}

# check DESC COMMAND... : COMMAND succeeds.
check() {
    local desc="$1"
    shift
    CHECKS=$((CHECKS + 1))
    if "$@"; then
        pass "$desc"
    else
        fail "$desc"
    fi
}

finish() {
    echo
    if [[ $FAILURES -ne 0 ]]; then
        echo "$FAILURES of $CHECKS checks failed"
        exit 1
    fi
    echo "all $CHECKS checks passed"
    exit 0
}
