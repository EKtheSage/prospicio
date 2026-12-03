---
type: Environment Fact
title: The R package's CRAN tarball and its vendored Rust crates
description: CRAN's Rust policy wants the crates in the package, built offline with at most two jobs, the rustc version reported, and their authors credited. cargo vendor of prospicio-r's lock file writes 611 crates (about 800 MB); cutting the crates no CRAN platform builds to their manifests leaves 240 with sources, 12.7 MB as vendor.tar.xz and a 16.1 MB source tarball, over CRAN's 10 MB guideline. Test files that read validation/ cannot run from the tarball.
tags: [environment, r, release, cran, rust]
status: stable
generated: { by: claude-code/local-session, at: 2026-12-03T12:00:00Z }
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
- `cargo metadata --filter-platform` is no guide to what is built: its
  resolve graph holds every optional dependency some feature could turn on
  (559 crates). `cargo tree -e normal,build --target <triple>` applies the
  feature resolver: 240 crates over the script's twelve targets, the
  Windows MSVC host included because build scripts run on the host.
- The other 371 crates keep their `Cargo.toml` and licence files, so cargo
  still reads the lock file offline. With tests, benches and examples
  dropped, the archive unpacks to 147 MB in 12,180 files and compresses to
  12.7 MB; the source tarball is 16.1 MB. The largest crates left are
  `windows-sys` 0.59 and 0.61 (17 to 18 MB each unpacked), `faer`, `libc`,
  `encoding_rs` and `windows_x86_64_msvc`.
- Two builds of the archive from the same lock file gave the same SHA-256:
  the script writes entries in sorted order with fixed owners, modes and
  times.
- `R CMD build` on Windows corrects `configure`'s missing execute bit and
  CRLF line endings, but `.gitattributes` keeps `configure` and
  `src/Makevars*` LF in every checkout anyway.

# Tests and threads under R CMD check

40 of the package's test files can run from the tarball. The other 64
read `validation/reference/` through `helper.R`'s `validation()` and
`reference()`, relative to the repository root where
`validation/scripts/run_r_tests.py` runs them, or the guides, or took five
seconds or more in CI's nightly `r` job (most of it NUTS sampling); the
script leaves them out of the tarball and CI still runs them all.

Rayon starts one thread per core and reads `RAYON_NUM_THREADS` once, when
its pool starts, so `.onLoad` sets it to 2 when `_R_CHECK_LIMIT_CORES_`
(set by `R CMD check --as-cran`) or `OMP_THREAD_LIMIT` (set on CRAN's
machines) is present and the user has not set it.
