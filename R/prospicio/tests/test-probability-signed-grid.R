library(prospicio)
source(file.path(local({ f <- grep("^--file=", commandArgs(FALSE), value = TRUE); if (length(f)) dirname(sub("^--file=", "", f[1])) else file.path("R", "prospicio", "tests") }), "helper.R"))

x <- grid_distribution(1, c(1, 2, 2, 1, 2), normalize = TRUE, zero_index = 2)
stopifnot(x@origin == -2, x@zero_index == 2, mean(x) == 0.125,
          cdf(x, -1) == 0.375, quantile(x, 0.125) == -2, lev(x, -1) == -1.125)
for (method in c("local_moment", "rounding", "lower")) {
  y <- discretize(x, 1, 3, method, zero_index = 1)
  stopifnot(identical(y@probs, c(0.375, 0.25, 0.375)), y@origin == -1,
            y@report$lower_tail_mass == 0.125, y@report$tail_mass == 0.25,
            y@report$mean_error == -0.125)
  expect_error_like(discretize(x, 1, 3, method), "negative")
}
stopifnot(grid_distribution(1, 1)@origin == 0)
expect_error_like(grid_distribution(1, 1, zero_index = 1), "zero_index")
expect_error_like(discretize(x, 1, 3, zero_index = 1.5), "zero_index")

# Tail averages and the ledger must use signed coordinates even when
# an unoccupied grid point is omitted from the source.
stopifnot(TVaR(x, 0) == mean(x), TVaR(x, 0.75) == 2,
          abs(window_tvar(x, 0, 0.375) + 4 / 3) < 1e-14)
book <- pnl_group("Book", "sell", list(pnl_leg("Premium", 10)), list(pnl_leg("Loss", identity)))
sparse <- grid_distribution(0.5, c(0.25, 0, 0, 0.75), zero_index = 2)
stopifnot(mean(ledger_result(pnl_ledger(x, list(book)))) == 9.875,
          mean(ledger_result(pnl_ledger(sparse, list(book)))) == 9.875)
