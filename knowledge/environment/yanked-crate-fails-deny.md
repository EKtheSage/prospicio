---
type: Environment Fact
title: A version yanked from crates.io turns unrelated pull requests red through the deny job
description: deny.toml fails a yanked version in Cargo.lock, and the deny job runs nightly and on any pull request that touches a Cargo file, deny.toml or ci.yml, so a yank fails pull requests that changed no dependency until the lock file is bumped; serde 1.0.229 did this on 2026-12-09.
tags: [environment, ci, dependencies]
status: stable
generated: { by: claude-code/local-session, at: 2026-12-10T00:00:00Z }
stale_after: 2027-06-10T00:00:00Z
sources:
  - id: deny
    resource: ../deny.toml
    title: deny.toml, the advisories section (yanked = "deny")
  - id: ci
    resource: ../.github/workflows/ci.yml
    title: ci.yml, the deny job and the changes job's deny filter
  - id: pr1358
    resource: https://github.com/EKtheSage/prospicio/pull/1358
    title: Pull request 1358, whose deny job failed after an edit to two comments in ci.yml
  - id: issue1309
    resource: https://github.com/EKtheSage/prospicio/issues/1309
    title: Nightly CI is red, with the deny job among the failed jobs
---

# Facts (2026-12-10)

* **`cargo deny` fails a yanked version.** `deny.toml` sets
  `yanked = "deny"`, so a version in `Cargo.lock` that its author has
  yanked from crates.io fails the check, though nothing in the repository
  changed.[^deny]
* **The `deny` job does not run on every pull request.** It runs on the
  nightly and manual runs, and on a pull request that touches a
  `Cargo.toml`, `Cargo.lock`, `deny.toml` or `ci.yml`. It does not run on
  a push to `main`.[^ci] So `main` stays green after a yank, the nightly
  run goes red, and the next pull request that touches one of those files
  fails on a dependency it did not change.
* **It happened with `serde` 1.0.229** (and `serde_core` and
  `serde_derive` at the same version). The nightly run reported the
  failed `deny` job,[^issue1309] and on 2026-12-09 a pull request that
  changed two comments in `ci.yml` and no dependency failed the same
  way.[^pr1358]

# What to do

* Read the open "Nightly CI is red" issue before you touch a `Cargo`
  file or `ci.yml`: a failed `deny` job there will fail your pull request
  too.
* The fix is a small pull request of its own that bumps the yanked
  packages in the lock file: `cargo update -p <crate>` moved `serde`,
  `serde_core` and `serde_derive` to 1.0.230, after which
  `cargo deny check` passed locally (cargo-deny 0.20.2).
* Until that merges, a pull request that would trip the job only through
  an edit to `ci.yml` comments can leave the edit for later.

[^deny]: `deny.toml`, `[advisories]`.
[^ci]: `.github/workflows/ci.yml`: the `deny` job's `if`, and the line
    `out deny` in the `changes` job.
[^pr1358]: Pull request 1358, the run on its commit that edited `ci.yml`.
[^issue1309]: Issue 1309.
