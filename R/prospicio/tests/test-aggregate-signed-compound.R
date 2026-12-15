library(prospicio)
source(file.path(local({ f <- grep("^--file=", commandArgs(FALSE), value = TRUE); if (length(f)) dirname(sub("^--file=", "", f[1])) else file.path("R", "prospicio", "tests") }), "helper.R"))

x <- grid_distribution(1, c(0.5, 0, 0, 0.5), zero_index = 2)
n <- binomial_count(2, 0.5)
g <- compound_distribution(n, x, 7, "fft", zero_index = 4)
stopifnot(g@origin == -4, max(abs(g@probs - c(1, 0, 4, 2, 4, 4, 1) / 16)) < 1e-13,
          g@report$validation$passes)
expect_error_like(compound_distribution(n, x, 7, "panjer"), "both signs")
negative <- grid_distribution(1, c(0.25, 0.5, 0.25), zero_index = 2)
reflected <- compound_distribution(poisson_count(2), negative, 3)
stopifnot(reflected@origin == -2, reflected@report$lower_tail_mass > 0,
          reflected@report$tail_mass == 0, !reflected@report$validation$passes)

x <- affine_distribution(gamma_distribution(4, 2.5), shift = -10)
n <- poisson_count(5)
size <- recommend_grid(n, x, log2 = 13, signed = TRUE)
a <- compound_auto(n, x, log2 = 13, signed = TRUE)
stopifnot(size$origin == a@origin, a@origin < 0, a@zero_index == size$zero_index,
          abs(mean(a)) < 1e-4, a@report$validation$passes)
v <- validate_grid(n, x, size$step, size$points, zero_index = size$zero_index)
stopifnot(identical(v, a@report$validation))
audit <- audit_grid(n, x, log2 = 13, signed = TRUE)
stopifnot(audit$zero_index > 0, audit$cells$zero_index[[1]] == size$zero_index,
          identical(audit$validation[[1]]$flags, v$flags))
