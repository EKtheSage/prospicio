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
