---
type: Environment Fact
title: The R package's CRAN tarball and its vendored Rust crates
description: CRAN's Rust policy wants the crates in the package, built offline with at most two jobs, the rustc version reported, and their authors credited. cargo vendor of prospicio-r's lock file writes 612 crates (about 800 MB); 258 keep sources, less the data and Windows bindings no build reads, which makes a 12.5 MB vendor.tar.xz in a 16.4 MB tarball, over CRAN's 10 MB guideline. CRAN's Windows machine had Rust 1.92 on 2026-12-19, so the tarball declares that minimum while the workspace needs 1.101. R's check of compiled code takes minutes on Windows in proportion to the library's unwind data.
tags: [environment, r, release, cran, rust]
status: stable
generated: { by: claude-code/local-session, at: 2026-12-03T12:00:00Z }
verified: { by: process:ci, at: 2026-12-12T14:50:00Z }
stale_after: 2027-06-03T00:00:00Z
sources:
  - id: rust-policy
    resource: https://cran.r-project.org/web/packages/using_rust.html
    title: Using Rust in CRAN packages (revision 6279, simplified 2023-07-13)
  - id: policy
    resource: https://cran.r-project.org/web/packages/policies.html
    title: CRAN Repository Policy (revision 6985)
  - id: rextendr
    resource: https://github.com/extendr/rextendr/tree/main/inst/templates
    title: rextendr 0.5.0's CRAN templates (Makevars.in, msrv.R, config.R)
  - id: script
    resource: ../../validation/scripts/cran_tarball.py
    title: The script that builds and checks the tarball
  - id: staging
    resource: ../validation/scripts/test_cran_staging.py
    title: Stage the R tests and exercise the helper lookup and checkout filter
  - id: manual-check
    resource: ../../.github/workflows/cran.yml
    title: Check the same source archive and its PDF manual on five runners
  - id: manual-usage
    resource: ../../R/prospicio/tests/test-r-manual.R
    title: Check usage in the installed R help database
  - id: incoming-windows-071
    resource: https://win-builder.r-project.org/incoming_pretest/prospicio_0.7.1_20261215_063053/Windows/00check.log
    title: Windows incoming check for prospicio 0.7.1 on 2026-12-15
  - id: incoming-debian-071
    resource: https://win-builder.r-project.org/incoming_pretest/prospicio_0.7.1_20261215_063053/Debian/00check.log
    title: Debian incoming check for prospicio 0.7.1 on 2026-12-15
  - id: caviarpd
    resource: https://www.r-project.org/nosvn/R.check/r-devel-windows-x86_64/caviarpd-00install.html
    title: Installation log of another package with Rust on CRAN's Windows machine (2026-12-19)
  - id: r-sotools
    resource: https://github.com/wch/r-source/blob/trunk/src/library/tools/R/sotools.R
    title: R's check of compiled code (read_symbols_from_dll, check_compiled_code), read on 2026-12-30
  - id: rehearsal-dec12
    resource: https://github.com/EKtheSage/prospicio/actions/runs/48957503661
    title: Cross-platform CRAN rehearsal on 6d0e3a10 (2026-12-12)
---

# What CRAN asks of a package with Rust

From CRAN's Rust note and repository policy, as read on 2026-12-03:

- The Rust sources go in the package (`cargo vendor`, tarred with xz), or
  are downloaded from a reliable site with a checksum embedded; github.com
  does not count as reliable. The build must not need the Internet.
- `SystemRequirements: Cargo (Rust's package manager), rustc`, with any
  version stated. `configure` checks for `cargo` and `rustc`, on the PATH
  and in `~/.cargo/bin`, and asks the user to install them; the package
  never installs Rust itself.
- `cargo build -j N` defaults to every logical CPU; CRAN allows two.
- The installation log reports the rustc version, before compiling.
- The authors and copyright of every bundled crate are credited
  (`Authors@R` with `ctb`/`cph` roles, or a `Copyright` field pointing to a
  file).
- A source tarball should if possible stay under 10 MB; examples run a few
  seconds each; a package uses at most two cores while checked; nothing is
  written outside the session's temporary directory (so not `~/.cargo`).

The [current policy](https://cran.r-project.org/web/packages/policies.html)
(checked 2026-12-12) prefers bundled third-party sources and allows a
request for a larger source archive at submission. It asks for the archive
built with released or patched R to be checked with current R-devel, or
an explanation if that is impractical. The workflow passes that same
file to both Linux jobs. The R-devel logs have a separate artifact name
so the three released-R downloads keep their names.

rextendr 0.5.0's templates do the same things: they unpack
`src/rust/vendor.tar.xz` and copy `vendor-config.toml` into a
`CARGO_HOME` under `src/`, build with `-j 2 --offline`, print the cargo
and rustc versions from `configure`, and delete the unpacked crates and
the build directory after linking. `src/Makevars*` here follow them
without the configure-time templating.

# The numbers for prospicio 0.5.0

- `cargo metadata` in the bootstrapped `src/rust` cuts the root lock
  file's 645 packages to 623; every one keeps its workspace version and
  checksum.
- `cargo vendor --locked` writes 611 crates, about 800 MB: `windows`
  (111 MB), `tch` (80 MB), `winapi-*-pc-windows-gnu` (55 MB each) and
  other crates of optional Burn backends and other systems. It took about
  seven minutes on the local Windows machine.
- Neither cargo view alone says which crates a build compiles.
  `cargo metadata --filter-platform <triple>` holds every optional
  dependency some feature could turn on (559 crates).
  `cargo tree --target <triple>` applies the feature resolver but judges
  build dependencies and proc macros by the host of the machine running it:
  a tarball built on Linux that way lacked `windows_x86_64_msvc` (needed by
  build scripts on rustup's default Windows host) and failed to install on
  CI's Windows runner, and lacked macOS's `errno` backend and failed on
  macOS. The script intersects `cargo tree --target all` (feature-resolved,
  every platform) with the packages each target in its list reaches in
  `cargo metadata --filter-platform` (build dependencies included): 252
  crates, the same set from Linux and Windows.
- The other 359 crates keep their `Cargo.toml` and licence files, so cargo
  still reads the lock file offline. A kept crate loses `tests/`,
  `benches/` and `examples/` unless its other files name them (`winnow`
  includes `../examples/css/parser.rs` in its documentation).
- Licence and notice files come in many names, and the first version kept
  only `LICENSE`, `LICENSE-MIT`, `LICENSE-APACHE` and `COPYING` in the
  manifest-only crates: 141 files of 88 crates were missing, among them
  arrow's `LICENSE.txt` and `NOTICE.txt`, naga's and wgpu's
  `LICENSE.APACHE` and `LICENSE.MIT`, the windows crates'
  `license-apache-2.0` and `license-mit`, `COPYRIGHT`, `UNLICENSE`,
  `LICENSE-ZLIB`, `AUTHORS` and nested ones (`liblzma-sys/xz/COPYING.*`,
  `ring/third_party/fiat/LICENSE`, `zstd-sys/zstd/COPYING`). No crate of
  this lock file names a `license-file`. The script now keeps any file
  whose name starts with license or licence, unlicense,
  copying, copyright, notice, authors or patents (any case, followed by
  nothing or by `.`, `-`, `_` or a space), anywhere in the crate, and any
  file under a `LICENSES/` directory, unless it is source code (objc2's
  `copying.rs`): 999 files over the 611 crates, all present and byte for
  byte upstream's in the archive.
- `cargo vendor` writes each crate's `.cargo-checksum.json` with every
  file's SHA-256; cargo checks the listed files when it builds. The
  script lists the files it keeps with upstream's checksums (all but a
  manifest-only crate's empty `lib.rs`), and reads the archive back to
  check every file against the vendored crate.
- The archive unpacks to 215 MB in about 14,900 files and compresses to
  15.6 MB; the source tarball is 19.0 MB (15.1 and 18.5 MB before the
  licence files). The largest crates left are `windows-sys`
  0.59 and 0.61 (17 to 18 MB each unpacked), `faer`, `libc`, `encoding_rs`
  and `windows_x86_64_msvc`.
- Two builds of the archive on one machine from the same lock file gave the
  same SHA-256 (CI's Linux runner and the local Windows machine each); the
  script writes entries in sorted order with fixed owners, modes and times.
  Before the licence files were kept, a Linux and a Windows build differed
  by about 20 entries (14,777 against 14,797; the cause was not
  established). From f8aacedb on, CI's Linux build and a local Windows
  build give the same archive: 14,929 entries, SHA-256 `74284718...`.
- Installing from the tarball offline, with two jobs, took 418 to 513 s
  (Linux), 456 s to 12 min (macOS) and 10 min (Windows) on CI's runners,
  and 17 to 40 minutes on the local Windows machine.
- On Windows, `configure.win` found rustup's cargo in
  `%USERPROFILE%` `.cargo/bin` when the PATH lacked it, but
  `src/Makevars.win` ran plain `cargo`, so such an install would fail at
  the build. Rtools' make runs the recipe in its MSYS `sh`, where a PATH
  entry is an MSYS path (`/c/Users/...`): the recipe turns `USERPROFILE`
  into one and appends it to the PATH, after what is there. Tested with
  Rtools' make started from R and a profile path with a space; a shell
  started from Git Bash does not pass `USERPROFILE` on to Rtools' make,
  so such a test has to start make from R. CI's CRAN checks take
  the rustup directories (`.cargo/bin`, and Homebrew's `rustup/bin` on
  macOS, whose proxies the macOS runner links into `~/.cargo/bin` first)
  off the PATH on all three systems and fail if `cargo` or `rustc` is
  still found there.
- `R CMD build` on Windows corrects `configure`'s missing execute bit and
  CRLF line endings, but `.gitattributes` keeps `configure` and
  `src/Makevars*` LF in every checkout anyway.

# Tests and threads under R CMD check

In the first rehearsal 23 of 105 test files ran from the tarball in 33 to
38 s. The other 82 read the checkout (`helper.R`'s `validation()` and
`reference()`, or paths built from `"validation"`, relative to the
repository root where `validation/scripts/run_r_tests.py` runs them), or
the guides, or took five seconds or more in CI's nightly `r` job (most of
it NUTS sampling); the script leaves them out of the tarball and CI still
runs them all. `R CMD check` runs each test file without `--file`, so the
files' own lookup of `helper.R` falls back to `R/prospicio/tests/`; the
script rewrites that line to `source("helper.R")` in the shipped copies,
and also the shorter `source("R/prospicio/tests/helper.R")` that some
files use (the logistic credibility tests of #1284).

A test can run from a checkout and still prevent the tarball from
building if it omits the helper lookup. The check now applies the
packaging function to a temporary copy of the suite in CI and in
`cargo xtask check`. A standalone comment naming the corresponding
Rust test under `validation/tests/` no longer excludes the R test.
Executable lines that use `validation()` still exclude it.[^staging]

An exported S7 constructor can pass `tools::undoc()` and `tools::codoc()`
while an argument in its usage section lacks a description. With
`multi_year_fit(ptr)` in the help page, `tools::checkDocFiles()`
identified the missing `ptr` argument on the installed package just as
[the Linux CRAN check](https://github.com/EKtheSage/prospicio/actions/runs/48993880649/job/150695885229)
did. The generated-file check now runs it.

On `4c16bac8` the filter had excluded 14 tests on comments alone.
All 14 passed from a temporary directory outside the checkout.
The Bayesian logistic credibility test took 6.69 seconds in an
installed Windows build with one Rayon thread, so it stays on the
slow list. The staged count on that revision rises from 47 to 60.

Rayon starts one thread per core and reads `RAYON_NUM_THREADS` once, when
its pool starts. When the user has not set it, `.onLoad` sets it to 2
under `_R_CHECK_LIMIT_CORES_` (set by `R CMD check --as-cran`), or fewer
if `OMP_THREAD_LIMIT` (set on CRAN's machines) says so, and otherwise to
`OMP_THREAD_LIMIT`'s value when that is set. Under `R CMD check --as-cran`
the slowest examples then ran at a CPU to elapsed ratio of about 1.9
(16.5 s user, 8.7 s elapsed).

# The examples under R CMD check --as-cran

`--as-cran` runs the `\donttest` examples too, so every example has to
run. The first checks of the tarball (#1285 at 6ad01da9) failed on two
examples and warned on the help pages:

- `compartmental_fit`: model 2 has 55 parameters, more than the 30 cells
  of the six-year triangle the example used, and cannot be fitted on fewer
  than nine origin years. The example now builds a nine-year triangle with
  smooth paid and incurred patterns, and fits with 2 chains of 100 draws
  (about 1.4 s).
- `zeroinfl_fit`: the hurdle negative binomial did not converge on
  positive counts with no overdispersion; the example's counts are now
  overdispersed.
- `bayes_new_year` took 7.3 s under `\donttest`; with 500 simulations it
  ran as a plain example in about 1.2 s (elapsed). Its CPU time later
  reached 5.14 s on Windows (below); it now runs 200 simulations.
- The usage-and-arguments WARNING: the help pages it listed had arguments
  in their usage but not in their `@param`s (S7 constructors' `ptr`,
  properties of fitted objects, method arguments). They are documented,
  a method's own arguments under `...`, and four usage or example lines
  over 100 characters are wrapped.

At e6a1bea8 the 432 help topics' examples run in 5.9 s (Linux), 8.6 s
(macOS) and 15.1 s (Windows) in total; the slowest topic,
`fit_vine_copula`, takes 0.75 s on Linux and 2.4 s on Windows.

# Check results at e6a1bea8

`R CMD check --as-cran --no-manual` of the tarball, offline with an empty
`CARGO_HOME` (cargo wrote no file there): 0 ERRORs and 0 WARNINGs on
Linux, macOS and Windows. The NOTEs:

- CRAN incoming feasibility: the source tarball was 18.5 MB (19.0 MB
  with every licence file), over the
  10 MB guideline (the vendored crates). A check with CRAN's network
  access would also say "New submission".
- Future file timestamps ("unable to verify current time"), on CI's
  Linux check, which runs with no network, and on one of two local
  Windows checks; not on CI's Windows and macOS runners. The check could not read
  the time from a server; the NOTE is the check machine's, not the
  package's.

A local offline check on Windows 11 (R 4.5.3) of a tarball built there at
e6a1bea8, with an explicit `--run-donttest`, gave the same: 0 ERRORs,
0 WARNINGs and those two NOTEs, the install taking 25 min, the 432
examples 21.9 s in total and the 23 test files 47 s.

The installed size, 69.2 MB on Linux, 56.5 MB on macOS (51.6 MB of it
the compiled library) and 43.8 MB on Windows, is reported as INFO, not as
a NOTE. The install took 418 s (793 s CPU) on Linux, 12 min (21 min CPU)
on macOS and 10 min on Windows, within the two-job limit.

# Check results at 4d7b1ac1

With every licence file kept and the checks run with `cargo` and `rustc`
off the PATH (CRAN tarball run 47178682938): the build's self-test and
archive audit pass, two builds give the same `vendor.tar.xz` (15.59 MB),
and the tarball is 18.98 MB. `R CMD check --as-cran --no-manual` gives
0 ERRORs and 0 WARNINGs on Linux (2 NOTEs: size, clock), macOS and
Windows (1 NOTE each: size); the install took 342 s on Linux, 10 min on
macOS and 15 min on Windows, and cargo wrote nothing in the empty
`CARGO_HOME`. A local Windows 11 check of a tarball built there, with
`cargo` and `rustc` off the PATH and an explicit `--run-donttest`, ends
the same way with 1 NOTE (size); its installation log shows configure
and `Makevars.win` both using cargo and rustc 1.98.1 from
`%USERPROFILE%` `.cargo/bin`.

# Check results at the #1288 merge

The three platforms in [run 47310416501](https://github.com/EKtheSage/prospicio/actions/runs/47310416501)
checked the same 19,132,219-byte `prospicio_0.5.0.tar.gz` under R 4.6.2.
The run tested merge commit `22e1d5bf` for #1288 (PR head `22d7d770`).
Its tree matches the landed merge `4e7cfcf3` and includes the Bayesian
logistic credibility bindings. The package sources and build
inputs match `main` at `bf45bc93`. A second build checked reproducibility
of the vendored crate archive.

Each runner executed `R CMD check --as-cran --timings --no-manual`.
Cargo ran offline with an empty `CARGO_HOME`, and both Rust tools began
off PATH. Linux additionally ran the check in a network namespace with
network access disabled. Each platform ran the ordinary example pass and a
second pass with `--run-donttest`. The tarball included 23 test files and
`helper.R`. Packaging excluded 86 slow or checkout-dependent test files
and skipped vignette building. The checks omitted the PDF manual and
remote incoming checks and permitted missing suggested packages.
All three platforms recorded zero errors and zero warnings.

- Linux: 2 NOTEs, the tarball's size and the clock.
- macOS: 1 NOTE, the size.
- Windows: 2 NOTEs, the size and "Examples with CPU (user + system) or
  elapsed time > 5s": `bayes_new_year`, user 5.14 s, elapsed 2.62 s.

The `bayes_new_year` example was unchanged in #1288. Across three Windows
runs it used 4.42 s (run 47186078631, #1285), 2.19 s (run 47289818346)
and 5.14 s of user CPU time. The last timing crossed R's five-second
reporting threshold. These measurements leave the cause of the variation
between runs undetermined.

Timing the example's steps on Windows 11 (R 4.5.3, the installed 0.5.0
package, `RAYON_NUM_THREADS=2` as under `--as-cran`) put almost all of its
time in `monthly_pattern_draws(year, 48)`, the monthly reading of the new
year's 500 simulated patterns: 2.1 to 3.3 s of CPU time, about 5 ms a
row. The NUTS fit of 4 chains of 300 draws took about 0.05 s, and fewer
or shorter chains saved nothing measurable (2 chains of 150 or 200 draws
also failed the fit's R-hat checks and printed a warning). The example
therefore keeps 4 chains of 300 draws, now written out, and runs 200
simulations instead of 500 in the fit and the new year. With the package
built from `1f28694e`, over ten fresh R sessions each, the whole example
took 2.20 to 2.57 s of CPU time (user plus system) with 500 simulations
and 0.92 to 1.05 s with 200. With 200 the new year's mean loss ratio is
0.833 (0.833 with 500), its 5% and 95% points 0.651 and 1.027 (0.654 and
1.041), and the monthly pattern is 200 by 48, finite and reaching 1 at 48
months. Scaled from Windows CI's worst run, 5.14 s, the example should
take about 2.1 s there.

The maintainer takes the submission tarball from the release commit's
run and reports the NOTEs from that run (`docs/release.md`).

## Rehearsal on 2026-12-12

The [workflow run](https://github.com/EKtheSage/prospicio/actions/runs/48957503661)
on `6d0e3a10` built a 19,436,959-byte `prospicio_0.7.0.tar.gz`. The three
platforms checked this one source package with zero errors and warnings.
Each reported the maintainer and package size in the incoming feasibility
NOTE. Only Linux had another NOTE, for the remote time check. This run
predates the release tag and cannot establish the size or results of the
package the maintainer will submit (#1276).

## Incoming checks for 0.7.1

The 0.7.1 release checks skipped the PDF with `--no-manual`. On 2026-12-15
[Windows](https://win-builder.r-project.org/incoming_pretest/prospicio_0.7.1_20261215_063053/Windows/00check.log)
and [Debian](https://win-builder.r-project.org/incoming_pretest/prospicio_0.7.1_20261215_063053/Debian/00check.log)
ran R-devel r91093 on the 20,376,233-byte source package. Installation,
examples and tests passed. The PDF failed with and without an index.
Six occurrences of U+2227 and one of U+03C1 in four pricing topics
reached pdfLaTeX as literal characters. Writing the capped loss as
`min(X, a)` and the distortion as `rho_g` keeps the same formulas in
plain text. The leftover manual source was a consequence of the failure.

Debian also found arguments without usage in `aggregate.triangle`,
`subset.triangle` and `triangle_views`. Attaching the roxygen comments
to the S7 methods lets roxygen2 generate their six signatures. The
[installed help test](../../R/prospicio/tests/test-r-manual.R) checks
all pages with arguments. The [CRAN workflow](../../.github/workflows/cran.yml)
requires a nonempty PDF on each runner and enables the additional
Rd usage check on R versions that support it. A new package above the
size guideline still needs an explanation for the vendored sources.

In the [first rehearsal after the fix](https://github.com/EKtheSage/prospicio/actions/runs/49509830327),
R-devel and released R on Linux produced the PDF but skipped HTML
validation because the runner had no `tidy` command. The macOS runner's
system `tidy` was too old. Both conditions produced a NOTE and a zero
exit status. The workflow installs HTML Tidy on these two systems and
checks for an OK result on the HTML manual. Rtools supplies the Windows
executable.

The [maintenance checks with HTML Tidy](https://github.com/EKtheSage/prospicio/actions/runs/49514321387)
passed on the same corrected 0.7.1 test archive on all five runners.
Released R on Windows, macOS and Ubuntu and R-devel on Windows and
Ubuntu each checked the PDF, the HTML manual and the Rd usage sections.
The remaining NOTEs covered the archive size and, on Ubuntu, the
unavailable time check. The Windows R-devel run used r91093, the same
revision as the CRAN pretest. The Linux runners used Ubuntu. CRAN used
Debian.

### Local Windows check

On Windows 11 with R 4.5.3, an inherited `LC_CTYPE=C.UTF-8` printed
`Setting LC_CTYPE=C.UTF-8 failed` even for `Rscript --vanilla` without
a package. The process fell back to ASCII. With this setting, the
0.7.2 candidate installed offline but R interpreted the startup warning
as a DESCRIPTION check failure. Clearing that variable in the check
process let R select `English_United States.utf8` on this machine.
Check with `Rscript --vanilla -e 'print(Sys.getlocale("LC_CTYPE"))'`
before investigating a package metadata failure with this message.

# CRAN's Rust versions

Another package with Rust prints its versions in the installation logs on
CRAN's check pages. Read on 2026-12-30, `caviarpd` was built with rustc
1.92.0 on `r-devel-windows-x86_64` (log of 2026-12-19), 1.99.1 on
`r-devel-linux-x86_64-debian-gcc` (2026-12-29) and 1.93.0 on
`r-release-macos-arm64` (2026-09-25).[^caviarpd] The workspace's minimum,
1.101, is newer than all of them, so the script writes 1.92 (`CRAN_RUST`)
into the tarball's manifest and `SystemRequirements` and leaves the
sources alone. In 0.8.0 one name was missing on 1.92: the standard
library's `f64::consts::EULER_GAMMA` (since 1.94), which
`prospicio_math::special::EULER_GAMMA` replaces. No vendored crate asks
for more than 1.92 (Burn's and CubeCL's own minimum). `tools/rust-check.R`
asks for rustc's LLD on Windows only from 1.101 on, since the fault it
avoids starts there (`xll-builds.md`).

# The check time on Windows

CRAN's incoming check of 0.7.2 took 12 minutes on Windows without the
installation, over the limit of 10. R prints a time for a few steps only,
and those came to 6 minutes: examples 97 s, tests 108 s, R code 52 s, the
PDF manual 47 s, the HTML manual 43 s and the incoming step 13 s. The
timestamps of CI's own logs show the step without a printed time that
held most of the rest: `checking compiled code` took 205 to 375 s in
the four Windows runs of 0.7.2 and 0.8.0.

`tools:::check_compiled_code` calls `objdump -x` on the DLL three times
and reads its output through a pipe, one byte at a time (`rpipeGetc` in
R's `src/gnuwin32/run.c`), so the step's time follows the size of the
output. For 0.8.0 (Rust 1.92, linked as R links it) that was 38.1 MB in
909,000 lines, 84% of them the unwind data of 64,000 functions. A build
with `lto = "fat"` and one codegen unit leaves 18,600 functions and
14.9 MB, and the DLL shrinks from 50.2 to 31.4 MB. `VENDOR_CONFIG` in the
script turns it on for the tarball alone. Optimizing for size as well
(`opt-level = "s"`) took the DLL to 23.5 MB but left the listing at 14.5
MB, so the tarball keeps the normal level. On Linux the installed library
is 36.9 MB instead of 74.1 MB. The last step of the build runs on one
thread for minutes and used 2.8 GB of memory.

The other cut is in the tests. Each of the 71 files was a process of its
own that spent about a second loading the package (0.9 s here, most of it
S7 registering methods). In one process (`cran_tests.R`) all 71 take 7 s
on Linux.

Measured on GitHub's `windows-latest` runner with R-devel, without the
installation and the second examples run (`--run-donttest`), which CRAN's
machine does not do:

| Package | Rust | Total | Compiled code | Tests |
|---|---|---:|---:|---:|
| 0.7.2 (run 49570856631) | 1.100.1 | 12.0 min | 375 s | 93 s |
| 0.8.0 (run 51900656979) | 1.101.0 | 8.4 min | 205 s | 83 s |
| 0.8.0 (run 52081632512) | 1.101.0 | 9.7 min | 245 s | 100 s |
| 0.8.0 with the cuts above (run 52867104606) | 1.92.0 | 4.0 min | 75 s | under 10 s |

CRAN's own total for 0.7.2 was 12 minutes too, so this runner is a fair
guide, though single steps took up to twice as long there. R-devel's NOTE
about `forceSymbols` is gone in the last run.

The examples' time is mostly garbage collection: R's
`_R_CHECK_CONNECTIONS_LEFT_OPEN_` calls `gc()` after each of the 464
topics, 0.1 s each with the package loaded.

# What the archive leaves out

`vendor.tar.xz` went from 16.5 to 12.5 MB, and the tarball from 20.4 to
16.4 MB, with three cuts (2026-12-30):

- Data files that no code line of their crate names (test inputs,
  benchmark results, papers, lock files). A comment that names one does
  not keep it, nor an `examples/` directory (the `csv` crate's was 5.6 MB
  unpacked).
- The modules of `windows-sys` whose feature no build turns on: 1.9 MB
  unpacked stay of 18.2 MB, in each of its two versions.
- Crates reached only through dependencies of a platform outside
  `PLATFORMS`: the script intersected cargo's two views by package, and
  now does so by dependency. `tokio` had come in through Burn's
  WebAssembly dependencies. The `gnullvm` Windows hosts are off the list:
  `Makevars.win` builds for the GNU target only.

Leaving the neural networks (Burn) out would bring the archive to about
7.7 MB and the tarball to about 11.6 MB, still over 10 MB, so they stay.

[^caviarpd]: [Windows](https://www.r-project.org/nosvn/R.check/r-devel-windows-x86_64/caviarpd-00install.html),
    [Debian](https://www.r-project.org/nosvn/R.check/r-devel-linux-x86_64-debian-gcc/caviarpd-00install.html) and
    [macOS](https://www.r-project.org/nosvn/R.check/r-release-macos-arm64/caviarpd-00install.html) logs.
[^staging]: `validation/scripts/test_cran_staging.py` (#1276).
