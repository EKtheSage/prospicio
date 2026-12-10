# The package's S7 hooks (#1261). This file collates last, after every
# method registration in the other files (the `Collate` field, which
# roxygen2 writes from the `@include` tags, ends with it).
#
# S7_on_load() registers the methods this package defines on generics of
# other packages: `print`, `summary`, `mean`, `quantile`, `predict` and the
# other base and stats S3 generics. S7_on_unload() unregisters the methods
# registered on S7 generics of other packages and removes the hooks that
# S7_on_load() added. It does not remove S3 methods: the registrations on
# base and stats generics stay after unloadNamespace(), as base R leaves
# any package's, until the next load replaces them.
# S7_on_build() runs once, at the top level when the package is built: it
# removes the placeholders that `S7::method<-` leaves in the namespace for
# those external generics, so the namespace does not embed copies of them.

.onLoad <- function(libname, pkgname) {
  S7::S7_on_load()
  limit_threads_under_check()
  # The git commit this build came from, for provenance records (#1323).
  # roxygen2 loads the package before the wrappers are regenerated, when
  # the wrapper may not exist yet.
  if (exists("register_build_rust", envir = topenv(), mode = "function", inherits = FALSE)) {
    rust_result(register_build_rust())
  }
}

# The Rust code runs in parallel on rayon's pool, one thread per core
# unless RAYON_NUM_THREADS says otherwise, and rayon reads that variable
# once, when the pool starts. CRAN allows a package two cores while it is
# checked: `R CMD check --as-cran` sets _R_CHECK_LIMIT_CORES_, and CRAN's
# machines set OMP_THREAD_LIMIT. Only when the user has not set
# RAYON_NUM_THREADS: under the first the pool gets two threads (fewer if
# OMP_THREAD_LIMIT says so), and otherwise OMP_THREAD_LIMIT, when set,
# caps it at its own value (#1276).
limit_threads_under_check <- function() {
  if (nzchar(Sys.getenv("RAYON_NUM_THREADS"))) {
    return(invisible())
  }
  limit_cores <- Sys.getenv("_R_CHECK_LIMIT_CORES_")
  omp <- suppressWarnings(as.integer(Sys.getenv("OMP_THREAD_LIMIT")))
  if (is.na(omp) || omp < 1L) omp <- NA_integer_
  checked <- nzchar(limit_cores) && !identical(tolower(limit_cores), "false")
  n <- if (checked) min(2L, omp, na.rm = TRUE) else omp
  if (!is.na(n)) Sys.setenv(RAYON_NUM_THREADS = as.character(n))
  invisible()
}

.onUnload <- function(libpath) {
  S7::S7_on_unload()
}

S7::S7_on_build()
