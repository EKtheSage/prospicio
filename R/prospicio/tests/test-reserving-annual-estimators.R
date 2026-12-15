suppressMessages(library(prospicio))
source(file.path(local({ f <- grep("^--file=", commandArgs(FALSE), value = TRUE); if (length(f)) dirname(sub("^--file=", "", f[1])) else file.path("R", "prospicio", "tests") }), "helper.R"))

d <- utils::read.csv(validation("data", "genins.csv"), comment.char = "#")
tri <- triangle(d, "origin", "development", "value")
selection <- list("12" = list(average = "simple", n_periods = 5, drop_high = 1, drop_low = 1),
                  "24" = list(average = "regression"))
omit <- data.frame(kind = "link", origin = 2007, age = 12)
opening <- chain_ladder(tri, exclude = omit, by_age = selection)@ultimate
stopifnot(!identical(opening, chain_ladder(tri, by_age = selection)@ultimate))

for (kind in c("odp", "mack")) {
  first <- if (kind == "odp") odp_one_year else mack_one_year
  multi <- if (kind == "odp") odp_multi_year else mack_multi_year
  one <- first(tri, n_sims = 32, seed = 1399, by_age = selection, exclude = omit)
  path <- multi(tri, years = 3, n_sims = 32, seed = 1399, by_age = selection, exclude = omit)
  stopifnot(identical(unname(opening), unname(one@opening_ultimate)),
            identical(unname(opening), unname(path@opening_ultimate)),
            identical(draw_matrix(path@cdr)[, 1:10], draw_matrix(one@cdr)))
  expect_error_like(first(tri, by_age = list("120" = list())), "by_age")
  expect_error_like(multi(tri, years = 2, by_age = list("12" = list(average = "geometric"))),
                    "geometric")
}

# Supplying matching exclusions to Mack's own model is equivalent to
# inheriting them all, even with named links and overrides at some ages.
inherited <- mack_one_year(tri, n_sims = 32, seed = 1399, n_periods = 6,
                           exclude = omit, by_age = selection)
explicit <- mack_one_year(tri, n_sims = 32, seed = 1399, n_periods = 6, mack_n_periods = 6,
                          exclude = omit, by_age = selection)
stopifnot(identical(draw_matrix(inherited@cdr), draw_matrix(explicit@cdr)))
expect_error_like(mack_one_year(tri, mack_drop_high = c(1, 2)), "mack_drop_high")
expect_error_like(mack_one_year(tri, n_periods = 6, mack_n_periods = 7,
                                by_age = selection, exclude = omit), "n_periods")

# The observed ratios 2/1 and 0/2 are defined. The second origin's
# resampled starting amount is always zero.
small <- data.frame(origin = rep(2018:2020, 3:1), development = c(12, 24, 36, 12, 24, 12),
                    paid = c(1, 2, 3, 2, 0, 3))
zero <- triangle(small, "origin", "development", "paid")
simple <- list("12" = list(average = "simple"))
for (process in c("gamma", "none")) {
  expect_error_like(odp_bootstrap(zero, by_age = simple, n_sims = 4, seed = 11, process = process),
                    "resampled link starts at zero")
  expect_error_like(odp_one_year(zero, by_age = simple, n_sims = 4, seed = 11, process = process),
                    "4 of 4 simulations")
  expect_error_like(odp_multi_year(zero, years = 2, by_age = simple, n_sims = 4,
                                   seed = 11, process = process),
                    "resampled link starts at zero")
}
small$paid <- c(1e-20, 2e-20, 3e-20, 1e-20, 3e-20, 1e300)
large <- triangle(small, "origin", "development", "paid")
expect_error_like(odp_one_year(large, n_sims = 1, seed = 11), "gamma shape")
