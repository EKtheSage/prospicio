suppressMessages(library(prospicio))
source(file.path(local({ f <- grep("^--file=", commandArgs(FALSE), value = TRUE); if (length(f)) dirname(sub("^--file=", "", f[1])) else file.path("R", "prospicio", "tests") }), "helper.R"))

# The bootstraps keep each cell's summary by default (#1246,
# docs/design/reserving-v02.md decision 38 item 12): cell_levels on
# odp_bootstrap() and mack_bootstrap(), and completed() from a fit without
# its cells, as python/tests/test_reserving_completed_summary.py.

raa <- triangle(utils::read.csv(validation("data", "raa.csv"), comment.char = "#"),
                "origin", "development", "value")

for (boot in list(odp_bootstrap, mack_bootstrap)) {
  plain <- boot(raa, n_sims = 300, seed = 7, tail = 1.05)
  kept <- boot(raa, n_sims = 300, seed = 7, tail = 1.05, cells = TRUE)
  stopifnot(is.null(plain@cells))
  full <- completed(plain, raa)
  stopifnot(identical(full@levels, c(0.05, 0.5, 0.95)), full@n_sims == 300L)
  # The same triangle as from the kept cells.
  other <- completed(kept, raa)
  stopifnot(identical(is.na(full@std_dev), is.na(other@std_dev)),
            identical(is.na(full@percentiles), is.na(other@percentiles)))
  near(full@std_dev[!is.na(full@std_dev)], other@std_dev[!is.na(other@std_dev)], rel = 1e-12)
  near(full@percentiles[!is.na(full@percentiles)],
       other@percentiles[!is.na(other@percentiles)], rel = 1e-12)
  # The summary leaves the reserves as they were.
  none <- boot(raa, n_sims = 300, seed = 7, tail = 1.05, cell_levels = numeric(0))
  stopifnot(identical(plain@reserves@ptr$draw_matrix(), none@reserves@ptr$draw_matrix()))
  # A subset of the kept levels reads; another level needs the cells.
  stopifnot(identical(completed(plain, raa, levels = c(0.95, 0.05))@levels, c(0.95, 0.05)))
  expect_error_like(completed(plain, raa, levels = 0.995), "cell_levels")
  stopifnot(!is.na(completed(kept, raa, levels = 0.995)@percentiles[10, 10, 1]))
  # Levels of its own.
  own <- completed(boot(raa, n_sims = 200, seed = 3, cell_levels = c(0.25, 0.75)), raa)
  stopifnot(identical(own@levels, c(0.25, 0.75)))
  expect_error_like(boot(raa, cell_levels = 1.5), "cell_levels")
}
