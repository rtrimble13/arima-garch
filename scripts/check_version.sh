#!/usr/bin/env bash
# check_version.sh -- the version rules, checked on every pull request and every
# push to main (the `version` job in .github/workflows/ci.yml).
#
#   scripts/check_version.sh [--base REF]
#
# Every version that reaches main is a release (ADR 0002):
#
# 1. VERSION is X.Y.Z.
# 2. It is not below the latest release: the newest tag vX.Y.Z in HEAD's history.
# 3. Once what ships differs from that release's, the version is above it.
# 4. With --base (a pull request: the branch it merges into), a change to what
#    ships raises the version above the base's. The merge publishes it.
#
# What ships is the C++ library and CLI and the ag-viz package: CODE below. A pull
# request that touches only docs, tests, examples or tooling keeps the version.
#
# It needs the history and the tags: CI checks out with fetch-depth 0.
set -euo pipefail

cd "$(git rev-parse --show-toplevel)"

CODE=(src include cmake CMakeLists.txt python/ag_viz python/pyproject.toml)
semver='^[0-9]+\.[0-9]+\.[0-9]+$'

base_ref=""
if [[ "${1:-}" == "--base" && $# -eq 2 ]]; then
  base_ref="$2"
elif (( $# )); then
  echo "::error::usage: check_version.sh [--base REF]" >&2
  exit 2
fi

fail() { printf '::error::%s\n' "$*" >&2; exit 1; }
version_lt() {  # A < B
  [[ "$1" != "$2" && "$(printf '%s\n%s\n' "$1" "$2" | sort -V | head -1)" == "$1" ]]
}

[[ -f VERSION ]] || fail "there is no VERSION file: it holds the version this commit releases"
version="$(cat VERSION)"
[[ "${version}" =~ ${semver} ]] || fail "VERSION says '${version}', which is not X.Y.Z"
if [[ "$(git rev-parse --is-shallow-repository)" == "true" ]]; then
  fail "a shallow clone cannot be checked against the tags: git fetch --tags --unshallow"
fi

if [[ -n "${base_ref}" ]]; then
  git rev-parse -q --verify "${base_ref}^{commit}" >/dev/null || fail "no base ${base_ref}: fetch it"
  fork="$(git merge-base "${base_ref}" HEAD)"
  # A base from before the VERSION file has none; rules 2 and 3 still hold.
  base_version="$(git show "${base_ref}:VERSION" 2>/dev/null || true)"
  if [[ -n "${base_version}" ]] && ! git diff --quiet "${fork}" HEAD -- "${CODE[@]}" &&
     ! version_lt "${base_version}" "${version}"; then
    fail "this pull request changes what ships, and VERSION (${version}) is not above" \
         "${base_ref}'s (${base_version}). Merging it publishes a release:" \
         "scripts/release.sh bump patch|minor|major"
  fi
fi

tag="$(git describe --tags --abbrev=0 --match 'v[0-9]*.[0-9]*.[0-9]*' HEAD 2>/dev/null || true)"
if [[ -z "${tag}" ]]; then
  echo "version ${version}: no release tag in this history yet: ok"
  exit 0
fi
released="${tag#v}"
if version_lt "${version}" "${released}"; then
  fail "VERSION says ${version}, below the latest release ${tag}. Versions only go up."
fi
if [[ "${version}" == "${released}" ]] && ! git diff --quiet "${tag}" HEAD -- "${CODE[@]}"; then
  fail "what ships has changed since ${tag}, and VERSION still says ${released}:" \
       "scripts/release.sh bump patch|minor|major"
fi
echo "version ${version} (latest release ${tag}): ok"
