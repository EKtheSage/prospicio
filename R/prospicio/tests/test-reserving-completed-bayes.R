suppressMessages(library(prospicio))
source(file.path(local({ f <- grep("^--file=", commandArgs(FALSE), value = TRUE); if (length(f)) dirname(sub("^--file=", "", f[1])) else file.path("R", "prospicio", "tests") }), "helper.R"))

# The completed triangle of the Bayesian models (#1247,
# docs/design/reserving-v02.md decision 38): cell_levels and cells on
# bayes_odp() and bayes_odp_segments(), and completed() on their fits, as
# python/tests/test_reserving_completed_bayes.py.

raw <- utils::read.csv(validation("data", "raa.csv"), comment.char = "#")
raa <- triangle(raw, "origin", "development", "value")
quick <- function(tri, ...) {
  suppressWarnings(bayes_odp(tri, chains = 2, tune = 200, draws = 200, n_sims = 400,
                             seed = 5, ...))
}

plain <- quick(raa)
kept <- quick(raa, cells = TRUE)
stopifnot(is.null(plain@cells), identical(kept@cells@dims, c("origin", "development")))
stopifnot(identical(plain@reserves@ptr$draw_matrix(), kept@reserves@ptr$draw_matrix()))
full <- completed(plain, raa)
stopifnot(identical(full@levels, c(0.05, 0.5, 0.95)), full@n_sims == 400L)
other <- completed(kept, raa)
stopifnot(identical(is.na(full@std_dev), is.na(other@std_dev)))
near(full@std_dev[!is.na(full@std_dev)], other@std_dev[!is.na(other@std_dev)], rel = 1e-12)
expect_error_like(completed(plain, raa, levels = 0.995), "cell_levels")
stopifnot(!is.na(completed(kept, raa, levels = 0.995)@percentiles[10, 10, 1]))
none <- quick(raa, cell_levels = numeric(0))
stopifnot(identical(none@reserves@ptr$draw_matrix(), plain@reserves@ptr$draw_matrix()))
expect_error_like(completed(none, raa), "cells")
expect_error_like(quick(raa, cell_levels = 1.5), "cell_levels")

# Over segments: the cells move with each segment's reserves, and
# completed() needs one segment.
both <- triangle(rbind(cbind(raw, lob = "a"), transform(cbind(raw, lob = "b"), value = 2 * value)),
                 "origin", "development", "value", keys = "lob")
fits <- suppressWarnings(bayes_odp_segments(both, chains = 2, tune = 200, draws = 200,
                                            n_sims = 400, seed = 5,
                                            dependence = "rank_correlation",
                                            spearman = matrix(c(1, 0.6, 0.6, 1), 2)))
kept_fits <- suppressWarnings(bayes_odp_segments(both, chains = 2, tune = 200, draws = 200,
                                                 n_sims = 400, seed = 5,
                                                 dependence = "rank_correlation",
                                                 spearman = matrix(c(1, 0.6, 0.6, 1), 2),
                                                 cells = TRUE))
stopifnot(is.null(fits@cells), identical(kept_fits@cells@dims, c("lob", "origin", "development")))
expect_error_like(completed(fits, both), "segment")
b <- subset(both, lob = "b")
x <- completed(segment(fits, lob = "b"), b)
y <- completed(segment(kept_fits, lob = "b"), b)
near(x@percentiles[!is.na(x@percentiles)], y@percentiles[!is.na(y@percentiles)], rel = 1e-12)

# bayes_bf(): the same, with a premium column.
premium <- triangle(transform(raw, premium = 20000), "origin", "development",
                    c("value", "premium"))
bf <- function(...) {
  suppressWarnings(bayes_bf(premium, "value", "premium", chains = 2, tune = 200, draws = 200,
                            n_sims = 400, seed = 5, ...))
}
plain_bf <- bf()
kept_bf <- bf(cells = TRUE)
stopifnot(is.null(plain_bf@cells), !is.null(kept_bf@cells),
          identical(plain_bf@reserves@ptr$draw_matrix(), kept_bf@reserves@ptr$draw_matrix()))
x <- completed(plain_bf, premium, "value")
y <- completed(kept_bf, premium, "value")
near(x@std_dev[!is.na(x@std_dev)], y@std_dev[!is.na(y@std_dev)], rel = 1e-12)
expect_error_like(completed(bf(cell_levels = numeric(0)), premium, "value"), "cells")

# bayes_bf_normalised(): the same.
bfn <- function(...) {
  suppressWarnings(bayes_bf_normalised(premium, "value", "premium", chains = 2, tune = 200,
                                       draws = 200, n_sims = 400, seed = 5, ...))
}
plain_bfn <- bfn()
kept_bfn <- bfn(cells = TRUE)
stopifnot(is.null(plain_bfn@cells), !is.null(kept_bfn@cells),
          identical(plain_bfn@reserves@ptr$draw_matrix(), kept_bfn@reserves@ptr$draw_matrix()))
x <- completed(plain_bfn, premium, "value")
y <- completed(kept_bfn, premium, "value")
near(x@std_dev[!is.na(x@std_dev)], y@std_dev[!is.na(y@std_dev)], rel = 1e-12)

# bayes_hierarchical_bf(): one program at a time, a thin one to the panel's last age.
long <- data.frame(
  program = c(rep("a", 6), rep("b", 3)),
  year = c(2021, 2021, 2021, 2022, 2022, 2023, 2022, 2022, 2023),
  age = c(12, 24, 36, 12, 24, 12, 12, 24, 12),
  paid = c(100, 150, 170, 110, 172, 130, 55, 80, 60),
  premium = c(250, 250, 250, 270, 270, 290, 120, 120, 130))
panel <- triangle(long, "year", "age", c("paid", "premium"), keys = "program")
hbf <- function(...) {
  suppressWarnings(bayes_hierarchical_bf(panel, "paid", "premium", apriori = 0.7,
                                         level_cv = 0.2, chains = 2, tune = 200, draws = 200,
                                         n_sims = 400, seed = 1, ...))
}
plain_h <- hbf()
kept_h <- hbf(cells = TRUE)
stopifnot(is.null(plain_h@cells),
          identical(kept_h@cells@dims, c("program", "origin", "development")),
          identical(plain_h@reserves@ptr$draw_matrix(), kept_h@reserves@ptr$draw_matrix()))
x <- completed(plain_h, panel, "paid", program = "b")
stopifnot(identical(x@development, c(12L, 24L, 36L)), x@status[1, 3] == "projected")
y <- completed(kept_h, subset(panel, program = "b"), "paid")
near(x@std_dev[!is.na(x@std_dev)], y@std_dev[!is.na(y@std_dev)], rel = 1e-12)
expect_error_like(completed(plain_h, panel, "paid"), "one program")

# meyers() and meyers_segments(): each reserve spread along its draw's pattern.
mlong <- data.frame(year = rep(1988:1993, 6:1),
                    age = unlist(lapply(6:1, function(k) 12 * seq_len(k))),
                    paid = c(952, 1529, 2813, 3647, 3724, 3832, 849, 1564, 2202, 2432,
                             2468, 983, 2211, 2830, 3832, 1657, 2685, 3169, 932, 1940, 1162),
                    premium = rep(c(5812, 4908, 5454, 5165, 5214, 5230), 6:1))
mtri <- triangle(mlong, "year", "age", c("paid", "premium"))
for (kind in c("crc", "csr", "cay")) {
  my <- function(...) {
    suppressWarnings(meyers(mtri, "paid", "premium", model = kind, chains = 2, tune = 200,
                            draws = 200, n_sims = 400, seed = 5, ...))
  }
  plain_m <- my()
  kept_m <- my(cells = TRUE)
  stopifnot(is.null(plain_m@cells), identical(kept_m@cells@dims, c("origin", "development")),
            identical(plain_m@reserves@ptr$draw_matrix(), kept_m@reserves@ptr$draw_matrix()))
  x <- completed(plain_m, mtri, "paid")
  y <- completed(kept_m, mtri, "paid")
  near(x@std_dev[!is.na(x@std_dev)], y@std_dev[!is.na(y@std_dev)], rel = 1e-12)
}
two <- rbind(cbind(lob = "a", mlong), cbind(lob = "b", transform(mlong, paid = 2 * paid,
                                                                    premium = 2 * premium)))
mtwo <- triangle(two, "year", "age", c("paid", "premium"), keys = "lob")
ms <- function(...) {
  suppressWarnings(meyers_segments(mtwo, "paid", "premium", chains = 2, tune = 200,
                                   draws = 200, n_sims = 400, seed = 5,
                                   dependence = "rank_correlation",
                                   spearman = matrix(c(1, 0.5, 0.5, 1), 2), ...))
}
plain_ms <- ms()
kept_ms <- ms(cells = TRUE)
stopifnot(is.null(plain_ms@cells),
          identical(kept_ms@cells@dims, c("lob", "origin", "development")))
mb <- subset(mtwo, lob = "b")
x <- completed(segment(plain_ms, lob = "b"), mb, "paid")
y <- completed(segment(kept_ms, lob = "b"), mb, "paid")
near(x@std_dev[!is.na(x@std_dev)], y@std_dev[!is.na(y@std_dev)], rel = 1e-12)
expect_error_like(completed(plain_ms, mtwo, "paid"), "one segment")
