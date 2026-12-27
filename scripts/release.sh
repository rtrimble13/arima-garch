#!/usr/bin/env bash
# release.sh -- set arima-garch's version. docs/versioning.md is the process; this
# is its mechanics.
#
#   scripts/release.sh               the version here, the latest release, and what
#                                    has merged since
#   scripts/release.sh bump BUMP     in a pull request that changes what ships: set
#                                    the version it releases, in VERSION
#   scripts/release.sh plan          for the release workflow: the version on this
#                                    commit and whether it is tagged (version=,
#                                    commit=, tagged=)
#
#   BUMP is patch, minor, major (from the version on main) or X.Y.Z.
#
# Every version that reaches main is a release (ADR 0002). Nothing here pushes or
# tags: .github/workflows/release.yml does, when the pull request merges.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

die() { printf 'error: %s\n' "$*" >&2; exit 1; }

semver='^[0-9]+\.[0-9]+\.[0-9]+$'
version_lt() {  # A < B
  [[ "$1" != "$2" && "$(printf '%s\n%s\n' "$1" "$2" | sort -V | head -1)" == "$1" ]]
}
version_at() { git show "$1:VERSION" 2>/dev/null || true; }
latest_tag() { git describe --tags --abbrev=0 --match 'v[0-9]*.[0-9]*.[0-9]*' HEAD 2>/dev/null || true; }

current="$(cat VERSION)"
[[ "${current}" =~ ${semver} ]] || die "VERSION says '${current}', which is not X.Y.Z"
tag="$(latest_tag)"
released="${tag#v}"
released="${released:-0.0.0}"

# What a bump counts from: the version on main, or the latest release if that is
# newer or main has no VERSION file.
base="$(version_at origin/main)"
if [[ -z "${base}" ]] || version_lt "${base}" "${released}"; then
  base="${released}"
fi

case "${1:-status}" in
  status)
    echo "version        : ${current}"
    echo "latest release : ${tag:-(none)}"
    if [[ "${current}" == "${released}" ]]; then
      echo "state          : released"
    else
      echo "state          : not tagged; merging this to main publishes v${current}"
    fi
    if [[ -n "${tag}" ]]; then
      echo "merged since ${tag}:"
      # sed reads to the end, so git log never writes to a closed pipe.
      git log --first-parent --format='  %s' "${tag}..HEAD" | sed -n '1,40p'
    fi
    ;;

  bump)
    [[ $# -eq 2 ]] || die "bump what? patch, minor, major or X.Y.Z"
    IFS=. read -r major minor patch <<< "${base}"
    case "$2" in
      patch) new="${major}.${minor}.$((patch + 1))" ;;
      minor) new="${major}.$((minor + 1)).0" ;;
      major) new="$((major + 1)).0.0" ;;
      *) new="${2#v}" ;;
    esac
    [[ "${new}" =~ ${semver} ]] || die "'${new}' is not X.Y.Z"
    version_lt "${base}" "${new}" || die "${new} does not come after ${base}, the version on main"
    echo "${new}" > VERSION
    echo "VERSION: ${current} -> ${new}. Commit it with the change; merging publishes v${new}."
    ;;

  plan)
    # The version as committed, not as edited here.
    version="$(version_at HEAD)"
    [[ "${version}" =~ ${semver} ]] || die "the committed VERSION '${version}' is not X.Y.Z"
    if commit="$(git rev-parse -q --verify "refs/tags/v${version}^{commit}")"; then
      tagged=true
    else
      commit="$(git rev-parse HEAD)"
      tagged=false
    fi
    printf 'version=%s\ncommit=%s\ntagged=%s\n' "${version}" "${commit}" "${tagged}"
    ;;

  -h|--help) sed -n '2,17p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//' ;;
  *) die "unknown command '$1' (try --help)" ;;
esac
