# Versioning

**Every version that reaches `main` is a release**
([ADR 0002](adr/0002-every-version-on-main-is-a-release.md)). The version is
written once, in the [`VERSION`](../VERSION) file. A pull request that changes what
ships raises it, and merging that pull request publishes the release: the tag
`vX.Y.Z`, the archive and the notes. Nobody tags by hand.

## TL;DR

- **Changing what ships:** run `scripts/release.sh bump patch|minor|major` and
  commit `VERSION` with the change. Merging it publishes the release.
- **Changing only docs, tests, examples or tooling:** leave `VERSION` alone. The
  merge releases nothing.
- **Contributors building locally:** your binary reports something like
  `1.1.3-4-gabc1234-dirty`. That's expected, and it's useful for bug
  triage.
- **Consumers of source archives:** the version is in `VERSION`. They don't need
  git or any extra tools.

## The release flow

1. A pull request that changes what ships (`src/`, `include/`, `cmake/`,
   `CMakeLists.txt`, `python/ag_viz/`, `python/pyproject.toml`) raises the version:

   ```bash
   scripts/release.sh               # the version, the latest release, what merged since
   scripts/release.sh bump minor    # or patch, major, X.Y.Z: from the version on main
   ```

2. CI's `version` job (`scripts/check_version.sh`) holds it to these rules:
   - `VERSION` is `X.Y.Z`, and never below the latest release;
   - in a pull request that changes what ships, it is above the base branch's;
   - once what ships differs from the latest release, it is above that release.
3. The pull request merges. [`.github/workflows/release.yml`](../.github/workflows/release.yml)
   finds that the version on `main` has no published release, and:
   - checks out the merge commit and tags the runner's own clone `vX.Y.Z`, so that
     the build resolves the release's version (below);
   - builds, runs the tests, and checks that `ag --version` prints `X.Y.Z`;
   - creates the tag at that commit and the GitHub release, with the archive, its
     checksum and notes generated from the merged pull requests' titles, grouped by
     label ([`.github/release.yml`](../.github/release.yml)).

If a build or test fails, nothing is tagged or published. After a transient failure,
run the workflow again from the Actions tab. After a real one, merge the fix. If the fix
changes what ships it takes the next version, and the failed one is never released.

**Which bump:** `major` for a breaking change, `minor` for a new feature or a fix
that moves a reported number or a file format, `patch` for any other fix.

**You never edit `CMakeLists.txt`, `main.cpp`, or any `__version__ = "..."` line.**
`VERSION` is the only place a version is declared, and the tag made from it is what
builds read.

## How the version is resolved

`cmake/GetVersion.cmake` defines `ag_get_version()`, which is called
from the root `CMakeLists.txt` *before* the `project()` declaration.
It tries each source in order:

1. **Git tag.** `git describe --tags --match 'v*.*.*' --dirty` in the
   repo root. On a tagged commit this returns `v1.2.3`; between tags
   it returns `v1.2.3-4-gabc1234` (4 commits past, short sha
   `abc1234`); with uncommitted changes a `-dirty` suffix is appended.
2. **`VERSION` file** at the repo root. Used when `.git` is absent. In a clone it is
   not used: a build past the last tag reports the tag it follows, not the version
   it will release.
3. **`0.0.0-unknown`.** Final fallback so configure never fails.

It exposes two variables:

| Variable             | Example                       | Used for                            |
| -------------------- | ----------------------------- | ----------------------------------- |
| `AG_VERSION_FULL`    | `1.2.3-4-gabc1234-dirty`      | `ag::kVersion`, CLI `--version`, JSON metadata |
| `AG_VERSION_NUMERIC` | `1.2.3`                       | `project(VERSION ...)`, library SOVERSION |

CMake's `project(VERSION ...)` is strict: it only accepts `x.y.z`. The
numeric variant strips any suffix so `project()` always succeeds.

The full string is what end users see (`./ag --version`) and what gets
embedded in saved models. Between tags, that string carries enough
information to identify the exact build — invaluable for bug reports.

## How the C++ side consumes it

A small header is generated at configure time:

- Template: [`cmake/Version.hpp.in`](../cmake/Version.hpp.in)
- Generated: `build/<preset>/generated/ag/Version.hpp`
- Exposed via `target_include_directories(arimagarch PUBLIC ...)` in
  [`src/CMakeLists.txt`](../src/CMakeLists.txt) so every consumer of
  the library gets it.

Two constants live in `namespace ag`:

```cpp
namespace ag {
inline constexpr const char* kVersion        = "1.2.3";  // or dev string
inline constexpr const char* kVersionNumeric = "1.2.3";
}
```

Consumers:

- [`src/cli/main.cpp`](../src/cli/main.cpp) wires `ag::kVersion` into
  the CLI `--version` flag.
- [`src/io/Json.cpp`](../src/io/Json.cpp) uses `ag::kVersion` in
  the default `ModelMetadata` constructor, so every saved model
  records the exact build that produced it.

If you add a new place that needs the version, include
`"ag/Version.hpp"` and read `ag::kVersion`. Do not introduce new
hardcoded strings.

## How the Python side consumes it

[`python/pyproject.toml`](../python/pyproject.toml) uses
[setuptools-scm](https://setuptools-scm.readthedocs.io/):

```toml
[build-system]
requires = ["setuptools>=77", "setuptools-scm>=8", "wheel"]

[project]
dynamic = ["version"]   # version comes from setuptools-scm, not from this file

[tool.setuptools_scm]
root = ".."             # pyproject.toml lives in python/; git root is one up
tag_regex = '^v(?P<version>[0-9]+\.[0-9]+\.[0-9]+)$'
version_file = "ag_viz/_version.py"
fallback_version = "0.0.0+unknown"
```

At install/build time, setuptools-scm reads the git tag and writes
`python/ag_viz/_version.py` (gitignored). At import time,
[`python/ag_viz/__init__.py`](../python/ag_viz/__init__.py) reads
`__version__` from that file, with a fallback to `importlib.metadata`
for installed packages where the source file isn't on disk.

setuptools-scm produces PEP 440 versions:

- At a tag: `1.2.3`
- Between tags with a clean tree: `1.2.4.dev4+gabc1234`
- Between tags with a dirty tree: `1.2.4.dev4+gabc1234.d20260525`

These are normal and expected for development installs.

## What contributors see

After cloning and building locally, the binary's version reflects
whatever your git checkout looks like:

| State                          | `./ag --version` output           |
| ------------------------------ | --------------------------------- |
| Exactly at a tag, clean tree   | `1.1.3`                           |
| 4 commits past, clean tree     | `1.1.3-4-gabc1234`                |
| 4 commits past, dirty tree     | `1.1.3-4-gabc1234-dirty`          |
| No `.git`, no `VERSION` file   | `0.0.0-unknown`                   |

For `ag-viz`, `import ag_viz; ag_viz.__version__` reflects the same
state in PEP 440 form.

This means: **if you file a bug report, the version string in your
output uniquely identifies your build.** Please include it.

## Edge cases and gotchas

### Re-tagging while a build directory exists

CMake doesn't automatically re-run configure when a new git tag is
created. `cmake/GetVersion.cmake` adds `.git/HEAD` and
`.git/packed-refs` to `CMAKE_CONFIGURE_DEPENDS`, which catches most
cases — but lightweight tags created without affecting `packed-refs`
may not trigger a reconfigure. If you create a tag and the version
string doesn't update, run:

```bash
make reconfigure        # via the project Makefile
# or
cmake --preset ninja-release
```

The release workflow always configures from a clean checkout, so
this only affects local builds. It creates the tag on GitHub, so fetch it first:
`git fetch --tags`.

### Source tarballs (no `.git`)

GitHub source tarballs (the auto-generated zip/tar.gz on the Releases
page, or anything from `git archive`) lack a `.git` directory. To
support those:

- `VERSION` is committed, so every source archive has it. An archive of `main`
  between releases reports the last version set there, without a commit.
- `cmake/GetVersion.cmake` reads `VERSION` when git is unavailable.
- For Python, setuptools-scm bakes `_version.py` into any built sdist
  or wheel, so installed consumers don't need git.

### `workflow_dispatch` runs

The release workflow can be run by hand from the Actions tab, on `main` only. It does
what a push does: it publishes the version on `main` if that has no release, and
otherwise finds nothing to do.

### PEP 440 local segments in the Python version

Between tags, setuptools-scm produces versions like
`1.2.4.dev4+gabc1234`. The `+gabc1234` is a PEP 440 "local version
segment." Most package indexes (including PyPI) reject local
segments. This is fine for local development installs but would need
attention if `ag-viz` is ever published to PyPI — at that point, the
release workflow should build the sdist from a tagged commit (so the
version is clean) rather than from arbitrary HEAD.

## Files involved

| File                                                                 | Role                                                       |
| -------------------------------------------------------------------- | ---------------------------------------------------------- |
| [`cmake/GetVersion.cmake`](../cmake/GetVersion.cmake)                | Resolves version from git/VERSION file/fallback            |
| [`cmake/Version.hpp.in`](../cmake/Version.hpp.in)                    | Template for the generated `ag/Version.hpp`                |
| [`CMakeLists.txt`](../CMakeLists.txt)                                | Calls `ag_get_version()` and `configure_file()`            |
| [`src/CMakeLists.txt`](../src/CMakeLists.txt)                        | Exposes the generated include dir; installs `Version.hpp`  |
| [`src/cli/main.cpp`](../src/cli/main.cpp)                            | Reads `ag::kVersion` for the `--version` flag              |
| [`src/io/Json.cpp`](../src/io/Json.cpp)                              | Reads `ag::kVersion` for saved-model metadata              |
| [`python/pyproject.toml`](../python/pyproject.toml)                  | Configures setuptools-scm                                  |
| [`python/ag_viz/__init__.py`](../python/ag_viz/__init__.py)          | Reads `__version__` from generated `_version.py`           |
| [`VERSION`](../VERSION)                                              | The version this commit releases                           |
| [`scripts/release.sh`](../scripts/release.sh)                        | Shows and raises the version                               |
| [`scripts/check_version.sh`](../scripts/check_version.sh)            | The rules CI holds the version to                          |
| [`.github/workflows/release.yml`](../.github/workflows/release.yml)  | Builds, tags and publishes the version on `main`           |
| [`.github/release.yml`](../.github/release.yml)                      | Groups the release notes by label                          |

## If something looks wrong

- `./ag --version` shows `0.0.0-unknown`: the build is missing both
  `.git` and the `VERSION` file. Restore `VERSION` at the repo root.
- Version doesn't update after a new tag locally: run `make reconfigure`.
- `ag_viz.__version__` is `0.0.0+unknown`: setuptools-scm couldn't
  find a tag *and* `_version.py` wasn't generated. Re-install with
  `make py-install` (or `pip install -e python/`) from inside a git
  checkout.
