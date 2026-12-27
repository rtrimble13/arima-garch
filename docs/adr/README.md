# Architecture decision records

Decisions that shape arima-garch: what it is for, what it promises the tools that
depend on it, and what it deliberately does not do. Each record states one decision,
the context that forced it, its consequences, and the alternatives that were
rejected. Read the relevant record before redesigning what it decided.

## How records are kept

- **One file per decision**, in this folder, named `NNNN-short-slug.md`, numbered
  from 0001 in the order written and never renumbered. The next free number is
  **0003**.
- **This README is the index.** A pull request that adds or supersedes a record
  updates the table below in the same pull request.
- **The format is fafnir's**, which the neighbouring repositories (fu, portable,
  alpha-tango) already use: a title `# ADR NNNN: <decision>`; a header list with
  Status, Date, Related and, where the decision serves a numbered requirement of a
  wider project, a line naming those requirement IDs (for the forecast platform,
  `RV-IDs`, defined in fafnir's
  [forecasts master roadmap](https://github.com/rtrimble13/fafnir/blob/main/doc/plans/operation-fafnir-forecasts-master-roadmap.md));
  then `## Context`, `## Decision`, `## Consequences` and
  `## Alternatives considered`.
- **Status** is Proposed, Accepted, or Superseded by ADR NNNN. A record is
  Proposed until the owner accepts it.
- **An accepted record is not edited to change its decision.** Corrections of fact
  and added links are fine. A reversal is a new record that names the one it
  supersedes.
- **What gets a record:** a decision that is hard to reverse or that a later
  contributor would otherwise have to rediscover, such as the project's role for
  another tool, a change to the model file format or the CLI's exit codes, or a
  change to how versions are made. A bug fix does not; its issue and pull request
  are the record.
- **A record is a documentation change.** Its pull request takes the
  `documentation` label (see [versioning.md](../versioning.md) and
  [CONTRIBUTING.md](../../CONTRIBUTING.md#versions-and-release-notes)). The code changes
  a record calls for come in their own pull requests, with their own labels.

The plan that follows from the records is in [roadmap.md](../roadmap.md).

## Index

| ADR | Decision | Status | RV-IDs |
|---|---|---|---|
| [0001](0001-role-in-the-forecast-platform.md) | arima-garch is the independent reference that norn's CI cross-checks its GARCH implementation against, not the forecast platform's production engine | Accepted | RV10, RV11 |
| [0002](0002-every-version-on-main-is-a-release.md) | Every version that reaches `main` is a release: the version is written in `VERSION`, and merging publishes it | Accepted | — |
