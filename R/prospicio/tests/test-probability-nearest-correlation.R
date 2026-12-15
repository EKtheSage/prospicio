library(prospicio)
source(file.path(local({ f <- grep("^--file=", commandArgs(FALSE), value = TRUE); if (length(f)) dirname(sub("^--file=", "", f[1])) else file.path("R", "prospicio", "tests") }), "helper.R"))

# nearest_correlation(): the nearest correlation matrix (#1341), the twin of
# python/tests/test_probability_nearest_correlation.py.

# Higham's example (2002): 0.7607 beside the diagonal and 0.1573 in the
# corners, to four decimals, under a floor of zero.
a <- matrix(c(1, 1, 0,
              1, 1, 1,
              0, 1, 1), 3, byrow = TRUE)
res <- nearest_correlation(a, min_eigenvalue = 0)
want <- matrix(c(1, 0.7607, 0.1573,
                 0.7607, 1, 0.7607,
                 0.1573, 0.7607, 1), 3, byrow = TRUE)
stopifnot(res$converged, res$changed, is.matrix(res$matrix), identical(dim(res$matrix), c(3L, 3L)))
near_abs(res$matrix, want, 1e-4)
near_abs(res$min_eigenvalue_before, 1 - sqrt(2), 1e-14)

# Pairwise correlations of 0.9, 0.9 and -0.9: no joint distribution has
# them, and the copulas refuse the matrix. Repaired, they accept it.
indefinite <- matrix(c(1, 0.9, 0.9,
                       0.9, 1, -0.9,
                       0.9, -0.9, 1), 3, byrow = TRUE,
                     dimnames = list(c("a", "b", "c"), c("a", "b", "c")))
expect_error_like(gaussian_copula(indefinite), "positive definite")
res <- nearest_correlation(indefinite)
x <- res$matrix
stopifnot(res$converged, res$changed, res$iterations > 0,
          all(diag(x) == 1), identical(x, t(x)),
          identical(dimnames(x), dimnames(indefinite)),
          gaussian_copula(x)@dimension == 3, t_copula(x, nu = 4)@dimension == 3)
# The closed form of the Rust test: the entries keep their signs at
# c = (1 - floor) / 2, and six of them move by 0.9 - c.
c0 <- (1 - 1e-8) / 2
near_abs(x, ifelse(diag(3) == 1, 1, c0 * sign(indefinite)), 1e-10)
near_abs(res$min_eigenvalue_before, -0.8, 1e-14)
near_abs(res$min_eigenvalue_after, 1e-8, 1e-10)
near_abs(res$min_eigenvalue_after, min(eigen(x, symmetric = TRUE, only.values = TRUE)$values), 1e-14)
near_abs(res$distance, sqrt(sum((x - indefinite)^2)), 1e-15)
near_abs(res$distance, sqrt(6) * (0.9 - c0), 1e-10)
near_abs(res$max_change, max(abs(x - indefinite)), 1e-15)

# A valid matrix comes back as it was.
again <- nearest_correlation(x)
stopifnot(!again$changed, again$iterations == 0, again$converged,
          again$distance == 0, again$max_change == 0, identical(again$matrix, x))

# A matrix that is not symmetric is read row by row, and the change is
# measured from it as it was given.
skew <- matrix(c(1, 0.5, 0.2,
                 0.3, 1, 0.1,
                 0.4, 0.3, 1), 3, byrow = TRUE)
res <- nearest_correlation(skew)
near_abs(res$matrix, (skew + t(skew)) / 2, 1e-15)
near_abs(res$distance, sqrt(0.06), 1e-14)
stopifnot(res$iterations == 1)
# Its mirror image gives the same matrix at the same distance.
mirrored <- nearest_correlation(t(skew))
stopifnot(identical(mirrored$matrix, res$matrix))
near_abs(mirrored$distance, res$distance, 1e-15)

# A diagonal that is not 1 is set to 1. Setting it already gives a positive
# definite matrix here, so the entry beside it stays, whatever the diagonal
# was: the iteration starts from a unit diagonal, and one sweep finds
# nothing to change.
for (d in c(1.3, -2, -1500)) {
  res <- nearest_correlation(matrix(c(d, 0.5, 0.5, d), 2))
  stopifnot(res$converged, res$iterations == 1,
            identical(res$matrix, matrix(c(1, 0.5, 0.5, 1), 2)),
            res$max_change == abs(d - 1))
  near(res$min_eigenvalue_before, d - 0.5, 1e-14, 0)
}

# The iterate ends below its floor by about the floor times the tolerance,
# which is more than rounding under a large floor, and is brought to it:
# left there, a result under a floor of 0.5 was moved again when it was
# given back.
for (floor in c(1e-3, 0.5, 0.9)) {
  res <- nearest_correlation(indefinite, min_eigenvalue = floor)
  stopifnot(res$converged)
  near_abs(res$min_eigenvalue_after, floor, 1e-14)
  again <- nearest_correlation(res$matrix, min_eigenvalue = floor)
  stopifnot(!again$changed, again$iterations == 0)
}

# Entries far outside [-1, 1]: the answer has 1 - floor beside the diagonal.
# The iteration rounds the floor away beside entries of 1e8, and the result
# is at it all the same.
res <- nearest_correlation(matrix(c(1, 1e8, 1e8, 1), 2))
stopifnot(res$converged, gaussian_copula(res$matrix)@dimension == 2)
near_abs(res$matrix[1, 2], 1 - 1e-8, 1e-14)
near_abs(res$min_eigenvalue_after, 1e-8, 1e-14)

# The sweep limit is reported and is not an error.
res <- nearest_correlation(indefinite, max_iterations = 2)
stopifnot(!res$converged, res$iterations == 2, all(diag(res$matrix) == 1))

# Errors.
good <- matrix(c(1, 0.5, 0.5, 1), 2)
expect_error_like(nearest_correlation(matrix(1, 2, 3)), "square")
expect_error_like(nearest_correlation(matrix(numeric(), 0, 0)), "non-empty")
expect_error_like(nearest_correlation(matrix(c(1, NA, 0.5, 1), 2)), "finite")
expect_error_like(nearest_correlation(good, min_eigenvalue = -1e-12), "min_eigenvalue")
expect_error_like(nearest_correlation(good, min_eigenvalue = 1), "min_eigenvalue")
expect_error_like(nearest_correlation(good, tolerance = 0), "tolerance")
expect_error_like(nearest_correlation(good, tolerance = 1), "tolerance")
expect_error_like(nearest_correlation(good, max_iterations = 0), "max_iterations")
expect_error_like(nearest_correlation(good, max_iterations = 2.5), "max_iterations")
