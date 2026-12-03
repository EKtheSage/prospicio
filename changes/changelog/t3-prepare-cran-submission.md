### Packaging

- The R package's CRAN source tarball: `validation/scripts/cran_tarball.py`
  builds it with the third-party crates vendored in
  `src/rust/vendor.tar.xz` and their authors in `inst/AUTHORS`, and checks
  it with `R CMD check --as-cran` offline; the Release workflow runs it on
  Linux, Windows and macOS (`cran.yml`). The package's `configure` now
  checks for `cargo` and `rustc` 1.92 or later and prints their versions,
  a vendored build runs offline with two jobs, and under `R CMD check` the
  Rust code uses two threads. The submission to CRAN stays the
  maintainer's (#1276, #1285).
