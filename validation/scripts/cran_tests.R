# Runs the package's test files in one R session. The CRAN tarball carries
# this file as tests/run-all.R and the test files in tests/cases/
# (validation/scripts/cran_tarball.py). R CMD check starts an R process for
# each file directly under tests/, and most of such a process went to
# loading the package. In the repository each file still runs in a process
# of its own (validation/scripts/run_r_tests.py).
#
# A file is evaluated in the global environment, as Rscript would, and what
# it leaves there, its options, environment variables and attached packages
# are undone before the next one. All files run; the failures stop the run
# at the end.

local({
  setwd("cases")
  files <- sort(list.files(pattern = "^test-.*[.]R$"))
  if (length(files) == 0L) stop("no test files in tests/cases/")
  attached <- search()
  envvars <- Sys.getenv()

  tidy <- function(opts) {
    rm(list = ls(globalenv(), all.names = TRUE), envir = globalenv())
    now <- options()
    added <- setdiff(names(now), names(opts))
    options(structure(vector("list", length(added)), names = added))
    options(opts)
    for (v in setdiff(names(Sys.getenv()), names(envvars))) Sys.unsetenv(v)
    do.call(Sys.setenv, as.list(envvars[nzchar(names(envvars))]))
    for (p in setdiff(search(), c(attached, "package:prospicio"))) {
      detach(p, character.only = TRUE)
    }
  }

  failed <- character()
  for (file in files) {
    opts <- options()
    start <- proc.time()[["elapsed"]]
    options(prospicio.test_file = file)
    ok <- tryCatch({
      source(file, local = FALSE, echo = FALSE, keep.source = FALSE)
      TRUE
    }, error = function(e) {
      call <- conditionCall(e)
      cat("Error", if (!is.null(call)) c(" in ", deparse(call)[1]), ": ", conditionMessage(e), "\n", sep = "")
      FALSE
    })
    tidy(opts)
    cat(sprintf("%s %s (%.1f s)\n", if (ok) "PASS" else "FAIL", file, proc.time()[["elapsed"]] - start))
    if (!ok) failed <- c(failed, file)
  }
  if (length(failed)) {
    stop(length(failed), " of ", length(files), " test files failed: ", paste(failed, collapse = ", "), call. = FALSE)
  }
  cat(length(files), "test files passed\n")
})
