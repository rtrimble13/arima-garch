# ADR 0002: every version that reaches main is a release

- Status: Proposed. The owner asked for it on 2026-12-27; merging its pull request
  accepts it.
- Date: 2026-12-27
- Related: [versioning.md](../versioning.md);
  [ADR 0001](0001-role-in-the-forecast-platform.md), whose decision 5 this replaces
  where it says the version is computed by Release Drafter; dorq's
  [ADR 0008](https://github.com/rtrimble13/dorq/blob/main/doc/adr/0008-every-version-on-main-is-a-release.md),
  the model

## Context

The version was the latest `vX.Y.Z` tag. Release Drafter kept a draft of the next
release, its number worked out from pull-request labels, and a release happened when
the owner pushed a tag by hand. Merged work therefore waited for that step: the
eleven pull requests merged on 2026-12-19 and 12-20 (#184 to #194) were still
unreleased a week later, while norn can only move its cross-check to a tagged
version.

dorq, fu, norn, portable and alpha-tango publish each version when it reaches `main`.
arima-garch was the exception.

## Decision

1. **The version is declared in one place, the `VERSION` file.** A pull request that
   changes what ships raises it with `scripts/release.sh bump`. What ships is `src/`,
   `include/`, `cmake/`, `CMakeLists.txt`, `python/ag_viz/` and
   `python/pyproject.toml`.
2. **Merging is the release.** On every push to `main`, the release workflow looks for
   a published release of `VERSION`. If there is none, it builds and tests the merge
   commit, checks that `ag --version` prints the version, and then creates the tag and
   the GitHub release.
3. **CI's `version` job is the gate** (`scripts/check_version.sh`): the version never
   goes down, and a change to what ships raises it.
4. **Builds still read the tag.** `cmake/GetVersion.cmake` and setuptools-scm are as
   they were, so a build between releases still names its commit.
5. **Release Drafter is removed.** GitHub generates the notes, grouped by the same
   labels (`.github/release.yml`). The `major`, `minor` and `patch` labels no longer
   set the version.

## Consequences

- A fix reaches users, and norn's cross-check, when it merges.
- The reviewer of a pull request approves its version number too.
- Two open pull requests that both change what ships must take different versions. The
  second to merge has to raise its own again, and the gate says so once it is brought
  up to date with `main`.
- The owner no longer edits the notes before publishing. A published release's notes
  can still be edited on GitHub.
- Release notes list a pull request that moved a number by its title, so its title
  must say so (ADR 0001, Consequences).

## Alternatives considered

- **Keep Release Drafter and publish its draft on every merge.** Nothing would be
  written in the source, but the version would depend on labels, which can be missing
  or wrong and can be changed after review. A documentation change would also publish
  a release.
- **Write the version in `CMakeLists.txt`, as dorq does.** The Python package would
  then need its own copy or a parser. `VERSION` was already the build's fallback when
  there is no git, so both sides can use it as it is.
