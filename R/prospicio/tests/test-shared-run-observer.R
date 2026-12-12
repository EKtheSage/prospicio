suppressMessages(library(prospicio))
source(file.path(local({ f <- grep("^--file=", commandArgs(FALSE), value = TRUE); if (length(f)) dirname(sub("^--file=", "", f[1])) else file.path("R", "prospicio", "tests") }), "helper.R"))

# Install a temporary progress handler without affecting subsequent tests.
local({
  old <- options(prospicio.progress = NULL)
  on.exit(options(old))
  data <- utils::read.csv(validation("data", "raa.csv"), comment.char = "#")
  tri <- triangle(data, "origin", "development", "value")
  simulate <- function() draw_matrix(odp_bootstrap(tri, n_sims = 513, seed = 11)@reserves)
  ordinary <- simulate()
  reports <- list()
  options(prospicio.progress = function(done, total) {
    reports[[length(reports) + 1L]] <<- c(done, total)
    NULL
  })
  stopifnot(identical(simulate(), ordinary),
            identical(reports, list(c(0, 513), c(256, 513), c(512, 513), c(513, 513))))
  options(prospicio.progress = function(done, total) done < 256)
  expect_error_like(simulate(), "run cancelled")
  options(prospicio.progress = function(done, total) TRUE)
  stopifnot(identical(simulate(), ordinary))
  options(prospicio.progress = "invalid")
  expect_error_like(simulate(), "prospicio.progress must be a function")
})
