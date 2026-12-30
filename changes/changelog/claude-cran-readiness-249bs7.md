### Packaging

- The R package's CRAN tarball builds with Rust 1.92, the version of CRAN's
  Windows machine; every other build from source still needs 1.101. The
  tarball is 16.4 MB instead of 20.4 MB, and its library is optimized as a
  whole, which makes it smaller and `R CMD check` faster (#1276).
- The R package accepts registered symbols only in `.Call()`
  (`R_forceSymbols()`), and `schedule_p_triangle()` has an example that
  runs (#1276).
