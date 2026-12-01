suppressMessages(library(prospicio))
source(file.path(local({ f <- grep("^--file=", commandArgs(FALSE), value = TRUE); if (length(f)) dirname(sub("^--file=", "", f[1])) else file.path("R", "prospicio", "tests") }), "helper.R"))

# The completed triangle of a fit (#1245, #1253, docs/design/reserving-v02.md
# decision 38): completed() on the chain ladder, Mack, the expected-loss
# methods and the ODP and Mack bootstraps, with the cases of
# validation/tests/reserving_completed.rs and
# python/tests/test_reserving_completed.py.

# Three origins of paid with a premium: factors 1.5 and 1.2.
hand <- triangle(data.frame(year = c(2020, 2020, 2020, 2021, 2021, 2022),
                            age = c(12, 24, 36, 12, 24, 12),
                            paid = c(100, 150, 180, 120, 180, 90),
                            premium = c(300, 300, 300, 320, 320, 350)),
                 "year", "age", c("paid", "premium"))

# The chain ladder by hand.
cl <- chain_ladder(hand, "paid")
full <- completed(cl, hand, "paid")
stopifnot(S7::S7_inherits(full, completed_triangle),
          identical(full@column, "paid"),
          identical(full@origins, c("2020", "2021", "2022")),
          identical(full@development, c(12L, 24L, 36L)),
          !full@has_tail_age,
          identical(full@latest_position, c(3L, 2L, 1L)),
          identical(full@status["2022", ], c("12" = "observed", "24" = "projected",
                                              "36" = "projected")),
          is.null(full@levels), is.null(full@n_sims), is.null(full@std_dev),
          is.null(full@percentiles))
near(full@values["2021", ], c(120, 180, 216), rel = 1e-12)
near(full@values["2022", ], c(90, 135, 162), rel = 1e-12)
near(full@incremental["2022", ], c(90, 45, 27), rel = 1e-12)
near(full@ultimate, cl@ultimate, rel = 1e-12)
near(full@reserves, cl@reserve, rel = 1e-12)

# A tail adds one age, where each row is at its ultimate.
tailed <- chain_ladder(hand, "paid", tail = 1.1)
full_tail <- completed(tailed, hand, "paid")
stopifnot(full_tail@has_tail_age, identical(full_tail@development, c(12L, 24L, 36L, 48L)))
near(full_tail@values[, 4], tailed@ultimate, rel = 1e-12)

# Bornhuetter-Ferguson by the formula: 2022's reserve emerges by the pattern.
bf <- bornhuetter_ferguson(hand, "paid", "premium", apriori = 0.7)
full_bf <- completed(bf, hand, "paid")
near(full_bf@values["2022", "24"], 90 + 0.7 * 350 * (1 / 1.2 - 1 / 1.8), rel = 1e-12)
near(full_bf@values[, "36"], bf@ultimate, rel = 1e-12)
cc <- cape_cod(hand, "paid", "premium")
near(completed(cc, hand, "paid")@values[, "36"], cc@ultimate, rel = 1e-12)

# GenIns against chainladder-python's full_triangle_.
genins <- triangle(utils::read.csv(validation("data", "genins.csv"), comment.char = "#"),
                   "origin", "development", "value")
reference <- utils::read.csv(validation("reference", "reserving_completed_python.csv"),
                             comment.char = "#")
for (tail in c(1, 1.05)) {
  rows <- reference[reference$method == sprintf("chain_ladder;tail=%s", format(tail)), ]
  stopifnot(nrow(rows) == 55)
  g <- completed(chain_ladder(genins, tail = tail), genins)
  for (k in seq_len(nrow(rows))) {
    parts <- strsplit(rows$arg[k], ":", fixed = TRUE)[[1]]
    col <- if (parts[2] == "ultimate") ncol(g@values) else parts[2]
    near(g@values[parts[1], col], rows$expected[k], rel = 1e-9)
  }
}

raa <- triangle(utils::read.csv(validation("data", "raa.csv"), comment.char = "#"),
                "origin", "development", "value")
# Mack's is its chain ladder's.
stopifnot(identical(completed(mack(raa), raa)@values, completed(chain_ladder(raa), raa)@values))

# The bootstraps: each projected cell's spread from the kept cells.
for (boot in list(odp_bootstrap, mack_bootstrap)) {
  fit <- boot(raa, n_sims = 300, seed = 7, tail = 1.05, cells = TRUE)
  b <- completed(fit, raa, levels = c(0.25, 0.5, 0.995))
  stopifnot(b@has_tail_age, identical(b@levels, c(0.25, 0.5, 0.995)), b@n_sims == 300L,
            identical(dim(b@percentiles), c(10L, 11L, 3L)),
            identical(dimnames(b@percentiles)$level, c("q25", "q50", "q99.5")))
  projected <- b@status == "projected"
  stopifnot(all(is.na(b@std_dev[!projected])), all(b@std_dev[projected] >= 0),
            all(b@percentiles[, , 1][projected] <= b@percentiles[, , 2][projected]),
            all(b@percentiles[, , 2][projected] <= b@percentiles[, , 3][projected]))
  near(b@values[, 11], b@ultimate, rel = 1e-12)
  frame <- as.data.frame(b)
  stopifnot(identical(names(frame), c("origin", "development", "value", "incremental",
                                      "projected", "std_dev", "q25", "q50", "q99.5")))
  stopifnot(identical(completed(fit, raa)@levels, c(0.05, 0.5, 0.95)))
  expect_error_like(completed(fit, raa, levels = 1.5), "levels")
  # Without the cells or their summary there is nothing to read.
  expect_error_like(completed(boot(raa, n_sims = 50, seed = 7, cell_levels = numeric(0)), raa),
                    "cells")
}

# One segment of several: choose it first.
raa_long <- utils::read.csv(validation("data", "raa.csv"), comment.char = "#")
two <- raa_long[rep(seq_len(nrow(raa_long)), 2), ]
two$lob <- rep(c("a", "b"), each = nrow(raa_long))
two$value <- two$value * rep(c(1, 2), each = nrow(raa_long))
both <- triangle(two, "origin", "development", "value", keys = "lob")
fits <- chain_ladder(both)
expect_error_like(completed(fits, both), "segment")
b_only <- subset(both, lob = "b")
near(completed(segment(fits, lob = "b"), b_only)@ultimate, segment(fits, lob = "b")@ultimate,
     rel = 1e-12)
boots <- odp_bootstrap(both, n_sims = 100, seed = 1, cells = TRUE)
expect_error_like(completed(boots, both), "segment")
stopifnot(completed(segment(boots, lob = "b"), b_only)@n_sims == 100L)

# Another triangle or column is refused; a point estimate takes no levels.
expect_error_like(completed(cl, hand, "premium"), "made on")
expect_error_like(completed(cl, hand, "paid", levels = 0.5), "levels")

# The printout.
stopifnot(startsWith(format(full)[1], "Completed triangle: paid"))
stopifnot(identical(as.data.frame(full)$projected, c(0, 0, 0, 0, 0, 1, 0, 1, 1)))
