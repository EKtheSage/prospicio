---
type: Finding
title: A NUTS fit is reproducible by seed on one machine and toolchain, not across C runtimes or machines
description: The same BayesOdp fit (RAA, 4 chains of 500 warm-up and 500 kept draws, seed 7) gives bit-identical draws run after run on one build, but different draws from the first kept draw on under Windows MSVC, Windows GNU (Rtools45) on the same CPU, and a Linux runner; its largest R-hat is 1.0083, 1.0078 and 1.0107, on either side of the 1.01 warning threshold, so a test must not pin where a statistic near a threshold falls.
tags: [bayes, nuts, reproducibility, windows, xll, testing]
status: stable
generated: { by: claude-code/local-session, at: 2026-12-01T00:00:00Z }
sources:
  - id: windows
    resource: process:local-session, issue #1244 (branch t3/fix-windows-rhat-warning)
    title: The probe run with cargo test on Windows 11 (Intel Core Ultra 9 285H), rustc 1.98.1, x86_64-pc-windows-msvc and x86_64-pc-windows-gnu linked with Rtools45 GCC 14.3.0, test profile (opt-level 1, dependencies 2), 2026-12-01
  - id: linux
    resource: https://github.com/EKtheSage/prospicio/actions/runs/46675638645
    title: The same probe on ubuntu-latest, rustc 1.98.1 x86_64-unknown-linux-gnu, glibc 2.43, test profile, 2026-12-01
  - id: test
    resource: ../crates/prospicio-xll/tests/bayes.rs
    title: short_chains_are_flagged_on_the_sheet, the worksheet test that replaced the pinned R-hat
---

# Finding

Measured on `main` at `464eb791`, everything on rustc 1.98.1 (LLVM 22.1.8)
and the `test` profile, with `BayesOdp` on RAA at 4 chains, warm-up equal
to the kept draws, 4,000 simulations, prior SD 10 and seed 7 (the settings
of `PRO.RES.BAYES.ODP(RAA, , 500, 4, 7, 4000)`). Both Windows columns ran
on the same machine, an Intel Core Ultra 9 285H:

| | Windows, MSVC | Windows, GNU (Rtools45) | Linux, glibc 2.43 |
|---|---|---|---|
| chain 1, first kept draw of `c` | 7.47732271973342 | 7.90107760759943 | 7.58085177401727 |
| largest R-hat, 500 draws, seed 7 | 1.008343 (a[9]) | 1.007762 | 1.010651 (b[5]) |
| R-hat warnings, 500 draws, seed 7 | none | none | b[5] |
| seeds 1 to 20 with a warning, 500 draws | 3 (1, 12, 19) | not run | 6 (2, 4, 7, 14, 17, 18) |
| smallest largest R-hat over seeds 1 to 20, 50 draws | 1.0471 | 1.0469 | 1.0465 |
| largest R-hat, 50 draws, seed 7 | 1.1021 | 1.1012 | 1.1012 |
| hash of `exp` and `ln` over a million points | `7c319e44...` | `1614474b...` | `334d6c98...` |

* On one build the fit is a pure function of its inputs: two runs on
  Windows MSVC gave the same largest R-hat to the last digit, as the
  add-in's cache assumes (`xll.md` decision 21).
* Across builds the draws differ from the first kept draw on, after 500
  warm-up iterations. The sampler, its seeds and the model code are the
  same. `f64::exp` and `f64::ln` call the C runtime's maths library, and a
  hash of both over a million points from -20 to 20 differs between all
  three (six spot values agreed bit for bit, so only some inputs round
  differently). On the same Windows CPU, the MSVC and GNU builds produced
  different `exp`/`ln` hashes and different first kept draws. The probe
  did not record which SIMD kernels ran or isolate which build difference
  changed the sampler trajectory. Between Windows and the Linux runner the
  CPU differs too, and its share was not isolated. The first differing
  step was not located.
* Every build's fit is a valid posterior; only their Monte Carlo noise
  differs. A statistic that sits near a threshold, like the largest R-hat
  of 500-draw chains around 1.01, falls on either side of it by build.
  The worksheet test of `PRO.RES.BAYES.ODP` pinned that one above 1.01,
  which held on Ubuntu CI (whose Rust tests run on Linux only) and failed
  on Windows (#1244). It now checks, at 500 and at 50 draws, that the
  diagnostics view raises exactly one warning reading `<name>: R-hat
  <the params view's R-hat to four decimals> is above 1.01` for each
  parameter above 1.01 and no R-hat warning for the others, and that the
  largest R-hat is above 1.01 only at 50 draws, where every seed from 1
  to 20 is above 1.046 on all three builds.
* At the defaults (1,000 draws) the margins are wide on Windows MSVC: the
  largest R-hat is 1.0032 on RAA and 1.0027 on GenIns, the smallest ESS
  2,125 against 400, so the parity test's "converged" checks stand.
* Linking the tests for `x86_64-pc-windows-gnu` with Rtools45's GCC
  (`C:\rtools45\x86_64-w64-mingw32.static.posix\bin` on `PATH`,
  `CARGO_TARGET_X86_64_PC_WINDOWS_GNU_LINKER=gcc`) fails with `ld.exe:
  cannot find -lgcc_eh`: that static GCC has the unwinder in `libgcc.a`
  and no `libgcc_eh.a`. An empty archive (`ar rcs libgcc_eh.a`) in a
  directory on `LIBRARY_PATH` links them, and all 290 worksheet tests
  pass. The R package does not meet this, since it links a static library
  through R's own build.
