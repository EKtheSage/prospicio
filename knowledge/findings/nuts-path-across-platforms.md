---
type: Finding
title: A NUTS fit is reproducible by seed on one platform, not across Linux and Windows
description: The same BayesOdp fit (RAA, 4 chains of 500 warm-up and 500 kept draws, seed 7) gives bit-identical draws run after run on one machine, but different draws on Linux (glibc) and Windows (MSVC) from the first kept draw on; its largest R-hat is 1.0107 on Linux and 1.0083 on Windows, on either side of the 1.01 warning threshold, so a test must not pin where a statistic near a threshold falls.
tags: [bayes, nuts, reproducibility, windows, xll, testing]
status: stable
generated: { by: claude-code/local-session, at: 2026-12-01T00:00:00Z }
sources:
  - id: windows
    resource: process:local-session, issue #1244 (branch t3/fix-windows-rhat-warning)
    title: The probe run with cargo test on Windows 11, rustc 1.98.1 x86_64-pc-windows-msvc, test profile (opt-level 1, dependencies 2), 2026-12-01
  - id: linux
    resource: https://github.com/EKtheSage/prospicio/actions/runs/46675638645
    title: The same probe on ubuntu-latest, rustc 1.98.1 x86_64-unknown-linux-gnu, glibc 2.43, test profile, 2026-12-01
  - id: test
    resource: ../crates/prospicio-xll/tests/bayes.rs
    title: short_chains_are_flagged_on_the_sheet, the worksheet test that replaced the pinned R-hat
---

# Finding

Measured on `main` at `464eb791`, both platforms on rustc 1.98.1 (LLVM
22.1.8) and the `test` profile, with `BayesOdp` on RAA at 4 chains, warm-up
equal to the kept draws, 4,000 simulations, prior SD 10 and seed 7 (the
settings of `PRO.RES.BAYES.ODP(RAA, , 500, 4, 7, 4000)`):

| | Windows, MSVC | Linux, glibc 2.43 |
|---|---|---|
| chain 1, first kept draw of `c` | 7.47732271973342 | 7.58085177401727 |
| largest R-hat, 500 draws, seed 7 | 1.008343 (a[9]) | 1.010651 (b[5]) |
| R-hat warnings, 500 draws, seed 7 | none | b[5] |
| seeds 1 to 20 with a warning, 500 draws | 3 (1, 12, 19) | 6 (2, 4, 7, 14, 17, 18) |
| smallest largest R-hat over seeds 1 to 20, 50 draws | 1.0471 | 1.0465 |
| largest R-hat, 50 draws, seed 7 | 1.1021 | 1.1012 |

* On one platform the fit is a pure function of its inputs: two runs on
  Windows gave the same largest R-hat to the last digit, as the add-in's
  cache assumes (`xll.md` decision 21).
* Across platforms the draws differ from the first kept draw on, after 500
  warm-up iterations. The sampler, its seeds and the model code are the
  same, so the difference comes from the platforms' floating point
  routines: `f64::exp` and `f64::ln` call the system's maths library
  (glibc on Linux, the Windows C runtime under MSVC). Six spot values of
  `exp` and `ln` agreed bit for bit, but a hash of both over a million
  points from -20 to 20 differed, so some inputs round differently. That
  this, and not another routine, starts the divergence is an inference:
  the first differing step was not located.
* Both platforms' fits are valid posteriors; only their Monte Carlo noise
  differs. A statistic that sits near a threshold, like the largest R-hat
  of 500-draw chains around 1.01, falls on either side of it by platform.
  The worksheet test of `PRO.RES.BAYES.ODP` pinned that one above 1.01,
  which held on Ubuntu CI (whose Rust tests run on Linux only) and failed
  on Windows (#1244). It now checks that the diagnostics view raises one
  R-hat warning for each parameter above 1.01 on the params view, at 500
  and at 50 draws, and that the largest R-hat is above 1.01 only at 50
  draws, where every seed from 1 to 20 is above 1.046 on both platforms.
* MinGW (`x86_64-pc-windows-gnu`) was not measured: the local machine has
  the Rust target but no MinGW linker.
