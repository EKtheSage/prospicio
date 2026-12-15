---
type: Environment Fact
title: One cargo build folder shared by two checkouts
description: Cargo 1.98 treats the workspace crates of two checkouts with the same sources as the same compiled unit when they share a build folder, so one checkout runs a binary that has the other checkout's path compiled in; xtask is such a binary.
tags: [environment, cargo, worktree, xtask, testing]
status: stable
generated: { by: claude-code/local-session, at: 2026-12-08T00:00:00Z }
stale_after: 2027-06-08T00:00:00Z
sources:
  - id: run
    resource: process:local-session, branch no-prose-local-fixes, 2026-12-08 (cargo 1.98.1, Windows)
    title: Two standalone copies of the repository built into one folder
  - id: root
    resource: ../xtask/src/main.rs
    title: xtask's root(), from CARGO_MANIFEST_DIR at compile time
---

# Facts (2026-12-08)

* Two copies of the repository at different paths, pointed at one build
  folder (`[build] target-dir` in `.cargo/config.toml`, or a junction named
  `target`), share their compiled workspace crates. After copy A had built
  `xtask`, `cargo xtask wasm` in copy B printed `Finished` in 1.45 s and
  ran A's binary: `wasm-bindgen` was told to read
  `<A>\target/wasm32-unknown-unknown/release/prospicio_wasm.wasm`.[^run]
* `xtask` takes the repository root from `CARGO_MANIFEST_DIR` at compile
  time, so a reused binary reads and checks the other copy's files.[^root]
  Any test that finds its data through `CARGO_MANIFEST_DIR` has the same
  exposure.
* Registry dependencies are safe to share, and sharing them saves the cold
  build (6 min 14 s for the `validation` test binary on this machine).[^run]
  The workspace crates are what must not be shared.

# What to do

* Give each worktree or copy its own `target/`. Do not set a common
  `CARGO_TARGET_DIR` or `target-dir` for checkouts that run at the same
  time or hold different edits.
* `RUSTC_WRAPPER=sccache` is the safe way to share compiled dependencies
  ([Where CI's time went](ci-runtime.md) has what it gains).

[^run]: Local session, branch no-prose-local-fixes, 2026-12-08.
[^root]: `xtask/src/main.rs`, `root()`.
