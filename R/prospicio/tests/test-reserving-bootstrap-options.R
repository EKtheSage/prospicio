suppressMessages(library(prospicio))
source(file.path(local({ f <- grep("^--file=", commandArgs(FALSE), value = TRUE); if (length(f)) dirname(sub("^--file=", "", f[1])) else file.path("R", "prospicio", "tests") }), "helper.R"))

# Abbreviating triangle as t was valid before fixed final sigmas were added.
d <- utils::read.csv(validation("data", "mcl.csv"), comment.char = "#")
tri <- triangle(d, "origin", "development", c("paid", "incurred"))
by_name <- munich_bootstrap(triangle = tri, n_sims = 25)
short <- munich_bootstrap(t = tri, n_sims = 25)
stopifnot(identical(draw_matrix(short@reserves_paid), draw_matrix(by_name@reserves_paid)))
expect_error_like(munich_bootstrap(tri, terminal = c(1, 2)), "terminal_sigmas")

# The one-year exposure argument also had valid short names before exclude.
premium <- utils::read.csv(validation("data", "genins_premium.csv"), comment.char = "#")
gp <- triangle(premium, "origin", "development", c("paid", "premium"))

# A single-segment path must not silently ignore the rank reordering.
d <- utils::read.csv(validation("data", "raa.csv"), comment.char = "#")
raa <- triangle(d, "origin", "development", "value")
for (kind in c("odp", "mack")) {
  first <- if (kind == "odp") odp_one_year else mack_one_year
  multi <- if (kind == "odp") odp_multi_year else mack_multi_year
  full <- first(gp, "paid", "bornhuetter_ferguson", exposure = "premium", n_sims = 32)
  brief <- first(gp, "paid", "bornhuetter_ferguson", e = "premium", n_sims = 32)
  short <- first(gp, "paid", "bornhuetter_ferguson", ex = "premium", n_sims = 32)
  stopifnot(identical(draw_matrix(brief@cdr), draw_matrix(full@cdr)),
            identical(draw_matrix(short@cdr), draw_matrix(full@cdr)))
  expect_error_like(first(raa, excl = NULL), "exclude")

  one <- first(raa, n_sims = 40, seed = 271, dependence = "synchronized")
  path <- multi(raa, years = 2, n_sims = 40, seed = 271, dependence = "synchronized")
  stopifnot(identical(draw_matrix(path@cdr)[, 1:10], draw_matrix(one@cdr)))
  rank <- first(raa, n_sims = 40, dependence = "rank_correlation", spearman = diag(1))
  stopifnot(nrow(draw_matrix(rank@cdr)) == 40L)
  expect_error_like(multi(raa, years = 2, dependence = "rank_correlation",
                          spearman = diag(2)), "rank_correlation")
  expect_error_like(first(raa, years = 2, dependence = "rank_correlation",
                          spearman = diag(1)), "rank_correlation")
}
