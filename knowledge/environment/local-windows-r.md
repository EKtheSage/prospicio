---
type: Environment Fact
title: R bindings and docs on the local Windows machine
description: How to build the R package, run R tests and regenerate binding docs locally on Windows, with the system R that is installed but not on PATH.
tags: [environment, bindings, r, python, windows]
status: stable
generated: { by: claude-code/local-session, at: 2026-10-06T00:00:00Z }
stale_after: 2027-01-06T00:00:00Z
sources:
  - id: setup
    resource: process:local-session setup agent, reserving v0.2 (PRs #131 to #136)
    title: Local R build check, 2026-10-05
  - id: r-libs
    resource: process:local-session, Compartmental PR C bindings (branch claude/bayes-compartmental-lognormal)
    title: R_LIBS with a Git Bash path, 2026-10-14
  - id: nuts-toolchain
    resource: process:local-session, R twin of the Meyers Monograph 8 guide (branch guides/reserving-meyers-r)
    title: NUTS draws of the R and Python builds, 2026-10-17
  - id: makevars
    resource: ../R/prospicio/src/Makevars.win
    title: The Windows link line, and the nightly CI run of 2026-11-17
  - id: r-lock
    resource: process:local-session, reinsurer default bindings (branch claude/reinsurer-default-980-bindings)
    title: 00LOCK-prospicio during cargo xtask generated, 2026-11-24
---

# Facts (2026-10-05)

* R 4.5.3 is installed at `C:/Program Files/R/R-4.5.3` but is not on PATH.
  Rtools45 is at `C:/rtools45`, and R finds it on its own. The user library
  already has S7, roxygen2, pkgload, pkgdown and ChainLadder. The Rust target
  `x86_64-pc-windows-gnu` is installed.[^setup]
* From a worktree root, in Git Bash:

  ```bash
  export R_HOME="C:/Program Files/R/R-4.5.3" PATH="/c/Program Files/R/R-4.5.3/bin:$PATH" R_LIBS="<worktree>/target/rlib" PYTHONUTF8=1
  mkdir -p target/rlib
  cargo clean -p extendr-ffi   # once, if prospicio-r was ever built without R visible
  cargo xtask docs --check     # over 10 minutes; run it in the background
  ```

* Without `cargo clean -p extendr-ffi`, extendr-api's build script panics
  with `NotPresent`: extendr-ffi caches its failed probe for R and does not
  rerun when `R_HOME` changes.
* `R_LIBS` per worktree keeps parallel sessions from overwriting each
  other's installed `prospicio` in the shared user library. Without it,
  `cargo xtask generated` (which installs the package) fails with `failed
  to lock directory ... 00LOCK-prospicio` while another worktree's install
  runs.[^r-lock]
* `R_LIBS` must hold Windows paths (`C:/Users/...`), separated by `;`.
  A Git Bash path (`/c/Users/...`) is silently dropped: `R CMD INSTALL
  --library=/c/...` still installs there, but `Rscript` then loads the
  older `prospicio` of the default library, and a test fails on a function
  that is new in the branch.[^r-libs]
* `cargo xtask generated` ends with pkgdown's reference index, which
  needs pandoc: without it, it fails with `Pandoc not available` after
  every file is written. Quarto's pandoc serves:
  `RSTUDIO_PANDOC="C:\Program Files\Quarto\bin\tools"`. The user
  library's roxygen2 8.1.0 is older than the 8.1.1 the package was
  documented with. It warns of that and reports an inline code span in
  `risk.R` that failed to evaluate, then writes the new `man/` pages and `NAMESPACE`
  without touching any other page (#1242, 2026-12-01).
* `PYTHONUTF8=1` is needed: without it great-docs fails at "Prepare freeze
  cache" with `'utf-8' codec can't decode byte 0x96`.
* `cargo xtask r` and `cargo xtask python` (without `--check`) regenerate
  `man/`, `NAMESPACE` and the `.pyi` stub. A full run leaves no tracked-file
  churn.
* The R package (Rust target `x86_64-pc-windows-gnu`) and the Python
  extension (MSVC) on the same machine give different NUTS draws at the
  same seed: the last bit of `exp` and `ln` differs between the two
  toolchains, as between Windows and Linux. On Meyers' group 353 the CRC
  paid `logelr` mean is -0.3963 from R and -0.3958 from Python at seed 0.
  Samplers without NUTS (Mack, the ODP bootstrap, `draws()`) print the same
  digits. A guide shared by both bindings therefore checks NUTS results
  against tolerances, not digits.[^nuts-toolchain]
* A conda-forge R from pixi has no matching toolchain and cannot build the
  package; it can still run ChainLadder parity scripts.


# The system libraries of the Windows link (2026-11-19)

* `R/prospicio/src/Makevars.win` lists the system libraries Rust's standard
  library needs, from `cargo rustc -p prospicio-r --release --lib --target
  x86_64-pc-windows-gnu -- --print native-static-libs`. Rust 1.100
  (2026-11-12) added `-lsynchronization`; without it `R CMD INSTALL` fails
  on Windows with undefined references to `WakeByAddressSingle` and
  `WakeByAddressAll`. No pull request builds R on Windows, so only the
  nightly run shows it: rerun the command after a Rust release that breaks
  the link. It also runs on Linux with `gcc-mingw-w64-x86-64` installed
  (for `dlltool`).[^makevars]

[^setup]: Local R build check
[^r-libs]: R_LIBS with a Git Bash path
[^nuts-toolchain]: NUTS draws of the R and Python builds
[^makevars]: The Windows link line
[^r-lock]: 00LOCK-prospicio during cargo xtask generated
