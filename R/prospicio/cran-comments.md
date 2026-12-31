# Comments for the CRAN submission form

The text below goes into the form's comment field (`docs/release.md`, "The
CRAN submission"). Before submitting, fill in the sizes and the check
results from the release's own logs.

---

New submission. 0.7.1 and 0.7.2 were archived by the incoming checks on
2026-12-15 and were never on CRAN. Changes since 0.7.2 for those checks:

* Check time. The incoming check of 0.7.2 took 12 minutes on Windows. The
  library is now optimized as a whole and is much smaller, which shortens
  the check of the compiled code, and the tests run in one R process. The
  check without the installation now takes 4.0 minutes on GitHub's Windows
  runner with R-devel and Rust 1.92, where 0.7.2 also took 12.
* Size. The source package is 16.4 MB instead of 20.4 MB. 12.5 MB of it is
  src/rust/vendor.tar.xz, the sources and licences of the Rust crates the
  package builds from, bundled so that it installs without a network, as
  "Using Rust in CRAN packages" asks. We removed test data, unused Windows
  bindings and the crates of other platforms. We ask for an exception to
  the 10 MB limit for these sources.
* The package registers its native routines and now also sets
  R_forceSymbols(dll, TRUE).

The minimum Rust is 1.92, and the build uses at most two jobs. The authors
and licences of the bundled crates are in inst/AUTHORS.

## R CMD check results

0 errors, 0 warnings, 1 note on Windows, macOS and Linux with released R,
and on Windows and Linux with R-devel:

* New submission, and the size of the tarball (above).

Our Linux checks run without a network, so they also note that the current
time could not be verified.
