---
type: Environment Fact
title: Two failures of cargo xtask check on the local Windows machine
description: Until 2026-12-08 a full cargo xtask check failed twice on the local Windows machine for reasons outside any diff; clippy 1.98, older than CI's stable, flagged a loop in reserving_completed_pic.rs, and an xtask test compared extendr-wrappers.R byte for byte on a CRLF checkout.
tags: [environment, windows, clippy, xtask, line-endings]
status: stable
generated: { by: claude-code/local-session, at: 2026-12-08T00:00:00Z }
stale_after: 2027-06-08T00:00:00Z
sources:
  - id: run
    resource: process:local-session, cargo xtask check --changed on branch purge-narration-comments, 2026-12-08 (rustc 1.98.1, Windows, core.autocrlf true)
    title: A full local check, 3,475 s, two failed steps
  - id: ci
    resource: process:GitHub Actions runs of ci.yml on main, 2026-12-08 (dtolnay/rust-toolchain@stable)
    title: The same commit green on CI
  - id: eol
    resource: process:git ls-files --eol R/prospicio/R/extendr-wrappers.R, 2026-12-08
    title: The wrappers file is LF in the index and CRLF in a Windows checkout
---

# Facts (2026-12-08)

* A full `cargo xtask check --changed` took 3,475 s on the local Windows
  machine from a cold build folder: clippy 421 s, `cargo test` 1,804 s,
  rustdoc 157 s, the wasm32 check 233 s, the JavaScript package 834 s.[^run]
* Clippy 1.98.1 failed `validation/tests/reserving_completed_pic.rs` with
  `needless_range_loop`, on a loop that indexed two slices with one range
  variable. CI's stable toolchain passed the same commit.[^run][^ci] The
  local toolchain is the older one, so a local clippy failure on code that
  CI accepts points at a toolchain gap, not at the diff.
* The xtask test `committed_wrappers_raise_rust_errors` read
  `R/prospicio/R/extendr-wrappers.R` and compared it byte for byte with
  what the generator writes. Under `core.autocrlf` the checkout holds the
  file with CRLF and the generator writes LF, so the test failed on every
  Windows checkout and passed on CI.[^run][^eol]

# What changed

* The loop now zips the two slices, which both toolchains accept.
* The test drops carriage returns from the file before it compares.

[^run]: Local session, `cargo xtask check --changed`, 2026-12-08.
[^ci]: GitHub Actions, `ci.yml` on `main`, 2026-12-08.
[^eol]: `git ls-files --eol`, 2026-12-08: `i/lf w/crlf`.
