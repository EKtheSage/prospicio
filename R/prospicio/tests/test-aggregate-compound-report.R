library(prospicio)
source(file.path(local({ f <- grep("^--file=", commandArgs(FALSE), value = TRUE); if (length(f)) dirname(sub("^--file=", "", f[1])) else file.path("R", "prospicio", "tests") }), "helper.R"))

n <- poisson_count(50)
x <- gamma_distribution(4, 2.5)
for (pair in list(c(0.5, 2048), c(4, 512), c(0.25, 1024))) {
  h <- pair[[1]]
  k <- pair[[2]]
  g <- discretize(x, h, k, "rounding")
  a <- compound_distribution(n, g, k, "fft", source = x)
  b <- compound_distribution(n, g, k, "fft")
  stopifnot(identical(a@probs, b@probs),
            identical(a@report$validation, validate_grid(n, x, h, k)),
            identical(a@report$validation$passes, h == 0.5))
}
r <- compound_auto(n, x, log2 = 9)@report
stopifnot(identical(r$validation, validate_grid(n, x, r$sizing$step, r$sizing$points)))
short <- compound_distribution(n, grid_distribution(1, c(0, 1)), 4)
stopifnot("DEFECTIVE" %in% short@report$validation$flags)
audit <- audit_portfolio_grid(list(list(n, x)), step = 4, log2 = 9)
stopifnot(identical(audit$validation[[1]]$flags, validate_grid(n, x, 4, 512)$flags))
