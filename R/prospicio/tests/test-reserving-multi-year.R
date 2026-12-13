suppressMessages(library(prospicio))
source(file.path(local({ f <- grep("^--file=", commandArgs(FALSE), value = TRUE); if (length(f)) dirname(sub("^--file=", "", f[1])) else file.path("R", "prospicio", "tests") }), "helper.R"))

d <- utils::read.csv(validation("data", "raa.csv"), comment.char = "#")
raa <- triangle(d, "origin", "development", "value")
for (kind in c("odp", "mack")) {
  first <- if (kind == "odp") odp_one_year else mack_one_year
  multi <- if (kind == "odp") odp_multi_year else mack_multi_year
  one <- first(raa, n_sims = 40, seed = 271)
  path <- multi(raa, years = 3, n_sims = 40, seed = 271)
  annual <- draw_matrix(path@cdr)
  cumulative <- draw_matrix(path@cumulative_cdr)
  stopifnot(identical(path@origins, one@origins),
            identical(unname(path@opening_ultimate), unname(one@opening_ultimate)),
            identical(unname(path@opening_reserve), unname(one@opening_reserve)),
            identical(annual[, 1:10], draw_matrix(one@cdr)),
            identical(annual[, 1:10], cumulative[, 1:10]),
            max(abs(annual[, 1:10] + annual[, 11:20] + annual[, 21:30] -
                      cumulative[, 21:30])) < 1e-8)
  expect_error_like(multi(raa, years = 0), "years")
  expect_error_like(multi(raa, years = 1.5), "years")
}
