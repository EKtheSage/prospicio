suppressMessages(library(prospicio))
source(file.path(local({ f <- grep("^--file=", commandArgs(FALSE), value = TRUE); if (length(f)) dirname(sub("^--file=", "", f[1])) else file.path("R", "prospicio", "tests") }), "helper.R"))

y <- c(9, -3, 0)
pred <- c(8, 1, 100)
expected <- sqrt(stats::weighted.mean((y - pred)^2, abs(y)))
stopifnot(near_abs(weighted_rmse(y, pred, y), expected, 1e-14),
          near_abs(weighted_rmse(y, pred, abs(y)), expected, 1e-14))
expect_error_like(weighted_rmse(y, pred, c(0, 0, 0)), "positive total")
expect_error_like(weighted_rmse(y, pred, c(1, 2)), "one value")
expect_error_like(weighted_rmse(y, pred, c(1, 2, Inf)), "finite")
