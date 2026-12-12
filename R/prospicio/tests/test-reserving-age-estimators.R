suppressMessages(library(prospicio))
source(file.path(local({ f <- grep("^--file=", commandArgs(FALSE), value = TRUE); if (length(f)) dirname(sub("^--file=", "", f[1])) else file.path("R", "prospicio", "tests") }), "helper.R"))

d <- utils::read.csv(validation("data", "raa.csv"), comment.char = "#")
raa <- triangle(d, "origin", "development", "value")
selection <- list("12" = list(average = "simple", n_periods = 5, drop_high = 1, drop_low = 1),
                  "24" = list(average = "regression"))
fit <- chain_ladder(raa, by_age = selection)
first <- chain_ladder(raa, average = "simple", n_periods = 5, drop_high = 1, drop_low = 1)
second <- chain_ladder(raa, average = "regression")
m <- mack(raa, by_age = selection)
stopifnot(fit@ldf[[1]] == first@ldf[[1]], fit@ldf[[2]] == second@ldf[[2]],
          identical(fit@ldf[-(1:2)], chain_ladder(raa)@ldf[-(1:2)]),
          fit@std_err[[1]] > 0, sum(kept_links(raa, by_age = selection)[, 1]) == 3L,
          identical(m@alpha_by_age, c(0, 2, rep(1, 7))), identical(m@ldf, fit@ldf),
          is.finite(m@total_standard_error), m@total_standard_error > 0)
for (boot in list(mack_bootstrap, odp_bootstrap)) {
  a <- boot(raa, n_sims = 64, seed = 1399, by_age = selection, cells = TRUE)
  b <- boot(raa, n_sims = 64, seed = 1399, by_age = selection)
  stopifnot(identical(draw_matrix(a@reserves), draw_matrix(b@reserves)),
            !identical(draw_matrix(a@reserves), draw_matrix(boot(raa, n_sims = 64, seed = 1399)@reserves)))
}
expect_error_like(chain_ladder(raa, by_age = list(list())), "by_age")
expect_error_like(mack(raa, by_age = list("12" = list(typo = 1))), "by_age")
expect_error_like(odp_bootstrap(raa, by_age = list("120" = list())), "by_age")
expect_error_like(kept_links(raa, by_age = list("12" = list(n_periods = 0))), "n_periods")
