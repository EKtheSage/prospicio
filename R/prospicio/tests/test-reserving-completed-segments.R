suppressMessages(library(prospicio))
source(file.path(local({ f <- grep("^--file=", commandArgs(FALSE), value = TRUE); if (length(f)) dirname(sub("^--file=", "", f[1])) else file.path("R", "prospicio", "tests") }), "helper.R"))

# Completed triangles over segments and of latest valuations (#1250,
# docs/design/reserving-v02.md decision 38 item 20): completed() with the
# segment's keys in `...`, completed_frame() with every segment's, and
# completed() of a fit of a latest_valuation, with the cases of
# validation/tests/reserving_completed_segments.rs and
# python/tests/test_reserving_completed_segments.py.

raa_long <- utils::read.csv(validation("data", "raa.csv"), comment.char = "#")
two <- raa_long[rep(seq_len(nrow(raa_long)), 2), ]
two$lob <- rep(c("a", "b"), each = nrow(raa_long))
two$value <- two$value * rep(c(1, 2), each = nrow(raa_long))
both <- triangle(two, "origin", "development", "value", keys = "lob")
a_only <- subset(both, lob = "a")

# Each segment by its keys, from the whole triangle or its own.
fits <- chain_ladder(both)
mine <- completed(fits, both, lob = "a")
own <- completed(chain_ladder(a_only), a_only)
stopifnot(S7::S7_inherits(mine, completed_triangle), identical(mine@status, own@status))
near(mine@values[!is.na(mine@values)], own@values[!is.na(own@values)], rel = 1e-12)
near(completed(fits, a_only, lob = "a")@values[!is.na(own@values)],
     own@values[!is.na(own@values)], rel = 1e-12)
b <- completed(fits, both, lob = "b")
near(b@values[!is.na(b@values)], 2 * mine@values[!is.na(mine@values)], rel = 1e-12)
expect_error_like(completed(fits, both), "one segment")
stopifnot(!is.null(completed(mack(both), both, lob = "b")@prediction_error))

# One data frame of every segment, the key column first.
frame <- completed_frame(fits, both)
one <- as.data.frame(mine)
stopifnot(identical(names(frame)[1:3], c("lob", "origin", "development")),
          identical(names(frame)[-1], names(one)),
          nrow(frame) == 2 * nrow(one),
          identical(sort(unique(frame$lob)), c("a", "b")))
near(frame$value[frame$lob == "b"], 2 * frame$value[frame$lob == "a"], rel = 1e-12)
# On a fit of one segment it is that segment's table.
stopifnot(nrow(completed_frame(chain_ladder(a_only), a_only)) == nrow(one))

# The bootstraps by segment, from their summaries or their cells.
for (boot in list(odp_bootstrap, mack_bootstrap)) {
  plain <- boot(both, n_sims = 200, seed = 1250)
  x <- completed(plain, both, lob = "b")
  y <- completed(segment(plain, lob = "b"), subset(both, lob = "b"))
  near(x@std_dev[!is.na(x@std_dev)], y@std_dev[!is.na(y@std_dev)], rel = 1e-12)
  f <- completed_frame(plain, both)
  stopifnot(all(c("lob", "std_dev", "q05", "q50", "q95") %in% names(f)))
}
kept <- odp_bootstrap(both, n_sims = 200, seed = 1250, cells = TRUE)
stopifnot("q99.5" %in% names(completed_frame(kept, both, levels = 0.995)))

# Munich, paid and incurred, by segment.
mcl_long <- utils::read.csv(validation("data", "mcl.csv"), comment.char = "#")
mcl_two <- mcl_long[rep(seq_len(nrow(mcl_long)), 2), ]
mcl_two$lob <- rep(c("a", "b"), each = nrow(mcl_long))
mcl <- triangle(mcl_two, "origin", "development", c("paid", "incurred"), keys = "lob")
mcl_a <- subset(mcl, lob = "a")
munich <- munich_chain_ladder(mcl)
for (response in c("paid", "incurred")) {
  x <- completed(munich, mcl, response = response, lob = "a")
  y <- completed(munich_chain_ladder(mcl_a), mcl_a, response = response)
  near(x@values[!is.na(x@values)], y@values[!is.na(y@values)], rel = 1e-12)
  stopifnot(identical(sort(unique(completed_frame(munich, mcl, response = response)$lob)),
                      c("a", "b")))
}

# A pattern off the latest valuation's ages: a half-year grid, the latest
# value the only observed cell.
d <- latest_valuation(data.frame(year = c(2023, 2024), age = c(30, 18), paid = c(300, 100),
                                 premium = 1000),
                      "year", "paid", age = "age", exposure = "premium")
cdf <- c("12" = 4, "24" = 2, "36" = 1)
fit <- chain_ladder(d, ldf = cdf, ldf_kind = "cdf")
full <- completed(fit, d)
stopifnot(identical(full@column, "latest"),
          identical(full@development, c(12L, 18L, 24L, 30L, 36L)),
          identical(unname(full@status[2, ]),
                    c("missing", "observed", "projected", "projected", "projected")),
          is.na(full@values[2, 1]))
near(full@values[2, 3], 100 * sqrt(8) / 2, rel = 1e-12)
near(full@values[2, 5], fit@ultimate[2], rel = 1e-12)
stopifnot(nrow(completed_frame(fit, d)) == nrow(as.data.frame(full)))
bf <- bornhuetter_ferguson(d, apriori = 0.6, ldf = cdf, ldf_kind = "cdf")
near(completed(bf, d)@values[2, 3], 100 + 600 * (0.5 - 1 / sqrt(8)), rel = 1e-12)
other <- latest_valuation(data.frame(year = c(2023, 2024), age = c(30, 18), paid = c(301, 100)),
                          "year", "paid", age = "age")
expect_error_like(completed(fit, other), "not the fit's")

# Latest valuations over segments.
dd <- latest_valuation(data.frame(year = c(2023, 2024, 2023, 2024), age = c(24, 12, 24, 12),
                                  paid = c(150, 100, 300, 200), lob = c("a", "a", "b", "b")),
                       "year", "paid", age = "age", keys = "lob")
fit <- chain_ladder(dd, ldf = c("12" = 1.5, "24" = 1.2), ldf_kind = "ldf")
x <- completed(fit, dd, lob = "a")
y <- completed(fit, dd, lob = "b")
near(y@values[!is.na(y@values)], 2 * x@values[!is.na(x@values)], rel = 1e-12)
expect_error_like(completed(fit, dd), "one segment")
f <- completed_frame(fit, dd)
stopifnot(identical(names(f)[1:3], c("lob", "origin", "development")))
