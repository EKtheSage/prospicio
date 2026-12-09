library(prospicio)
source(file.path(local({ f <- grep("^--file=", commandArgs(FALSE), value = TRUE); if (length(f)) dirname(sub("^--file=", "", f[1])) else file.path("R", "prospicio", "tests") }), "helper.R"))

# expand_correlation(): a correlation matrix between classes expanded to
# their members (#1342), the twin of
# python/tests/test_probability_expand_correlation.py.

# Two classes with 0.3 between them, the members in classes 1, 1 and 2, and
# 0.5 between two members of one class: the matrix by hand.
classes <- matrix(c(1, 0.3,
                    0.3, 1), 2, byrow = TRUE)
want <- matrix(c(1, 0.5, 0.3,
                 0.5, 1, 0.3,
                 0.3, 0.3, 1), 3, byrow = TRUE)
res <- expand_correlation(classes, c(1, 1, 2), 0.5)
stopifnot(identical(names(res), c("matrix", "is_positive_definite", "defect")),
          is.matrix(res$matrix), identical(res$matrix, want),
          isTRUE(res$is_positive_definite), identical(res$defect, NA_character_),
          gaussian_copula(res$matrix)@dimension == 3)
# Integer indices, and one value of within per class: the class of one
# member has a value that is not used.
stopifnot(identical(expand_correlation(classes, c(1L, 1L, 2L), c(0.5, -1))$matrix, want))

# The classes by name, against the dimension names of the class matrix: a
# character vector, and a factor whose levels are in another order than the
# matrix, which is matched by its labels and not by its codes.
named <- matrix(c(1, 0.3,
                  0.3, 1), 2, byrow = TRUE, dimnames = list(c("b", "a"), c("b", "a")))
by_name <- expand_correlation(named, c("b", "b", "a"), 0.5)
stopifnot(identical(by_name$matrix, want), is.null(dimnames(by_name$matrix)))
members <- factor(c("b", "b", "a"))
stopifnot(identical(levels(members), c("a", "b")), identical(as.integer(members), c(2L, 2L, 1L)))
stopifnot(identical(expand_correlation(named, members, c(0.5, 0.2))$matrix, want))
# The names of class_of are the dimension names of the result.
res <- expand_correlation(named, c(x = "b", y = "a", z = "b"), c(0.5, 0.2))
stopifnot(identical(res$matrix,
                    matrix(c(1, 0.3, 0.5,
                             0.3, 1, 0.3,
                             0.5, 0.3, 1), 3, byrow = TRUE,
                           dimnames = list(c("x", "y", "z"), c("x", "y", "z")))))
# Only the row names, or only the column names.
rows_only <- matrix(c(1, 0.3, 0.3, 1), 2, dimnames = list(c("b", "a"), NULL))
cols_only <- matrix(c(1, 0.3, 0.3, 1), 2, dimnames = list(NULL, c("b", "a")))
stopifnot(identical(expand_correlation(rows_only, members, 0.5)$matrix, want),
          identical(expand_correlation(cols_only, members, 0.5)$matrix, want))

# The values of within by class name, in another order than the matrix's
# (b, then a): 0.5 goes to class a and 0.2 to class b, as c(0.2, 0.5) does
# by position, whether the members are given by name or by index.
by_class <- expand_correlation(named, c("a", "a", "b", "b"), c(a = 0.5, b = 0.2))$matrix
stopifnot(identical(by_class, matrix(c(1, 0.5, 0.3, 0.3,
                                       0.5, 1, 0.3, 0.3,
                                       0.3, 0.3, 1, 0.2,
                                       0.3, 0.3, 0.2, 1), 4, byrow = TRUE)),
          identical(by_class, expand_correlation(named, c("a", "a", "b", "b"), c(0.2, 0.5))$matrix),
          identical(by_class, expand_correlation(named, c(2, 2, 1, 1), c(a = 0.5, b = 0.2))$matrix),
          identical(by_class, expand_correlation(named, c(2, 2, 1, 1), c(b = 0.2, a = 0.5))$matrix),
          identical(by_class,
                    expand_correlation(cols_only, c(2, 2, 1, 1), c(a = 0.5, b = 0.2))$matrix))
# The name of a single value is not used: it is the value of every class.
stopifnot(identical(expand_correlation(classes, c(1, 1, 2), c(a = 0.5))$matrix, want))

# One member per class returns the class matrix, whatever within is.
three <- matrix(c(1, 0.45, -0.2,
                  0.45, 1, 0.35,
                  -0.2, 0.35, 1), 3, byrow = TRUE)
res <- expand_correlation(three, 1:3, 1)
stopifnot(identical(res$matrix, three), res$is_positive_definite)

# Two classes of two members, 0.1 within a class and 0.9 between them: the
# reduced matrix [[1.1, 1.8], [1.8, 1.1]] has the eigenvalue -0.7. It is
# reported and is not an error, and nearest_correlation() repairs it.
strong <- matrix(c(1, 0.9, 0.9, 1), 2)
bad <- expand_correlation(strong, c(1, 1, 2, 2), 0.1)
stopifnot(isFALSE(bad$is_positive_definite), grepl("reduced matrix", bad$defect, fixed = TRUE))
near_abs(sort(eigen(bad$matrix, symmetric = TRUE, only.values = TRUE)$values),
         c(-0.7, 0.9, 0.9, 2.9), 1e-14)
expect_error_like(gaussian_copula(bad$matrix), "positive definite")
repaired <- nearest_correlation(bad$matrix)
stopifnot(repaired$changed, repaired$converged, gaussian_copula(repaired$matrix)@dimension == 4)

# The other two reasons.
one <- expand_correlation(classes, c(1, 1, 2), 1)
stopifnot(!one$is_positive_definite,
          identical(one$defect, paste("the within-class correlation of a class of 2 members is 1,",
                                      "so two of its members are one variable")))
low <- expand_correlation(matrix(1), c(1, 1, 1), -0.6)
stopifnot(!low$is_positive_definite,
          identical(low$defect, paste("the within-class correlation -0.6 is too low for a class",
                                      "of 3 members: it must be above -1 / 2")))

# Errors.
expect_error_like(expand_correlation(matrix(1, 2, 3), c(1, 2), 0.5), "square")
expect_error_like(expand_correlation(matrix(c(1, 0.3, 0.2, 1), 2), c(1, 2), 0.5), "symmetric")
expect_error_like(expand_correlation(matrix(c(0.9, 0.3, 0.3, 1), 2), c(1, 2), 0.5),
                  "diagonal must be 1")
expect_error_like(expand_correlation(matrix(c(1, NA, 0.3, 1), 2), c(1, 2), 0.5), "finite")
expect_error_like(expand_correlation(matrix(c(1, 1.5, 1.5, 1), 2), c(1, 2), 0.5),
                  "entries must be in [-1, 1]")
# Indices count from one, up to the number of classes.
for (bad_index in list(c(1, 3), c(0, 1), c(1, 1.5), c(1, NA), c(-1, 1))) {
  expect_error_like(expand_correlation(classes, bad_index, 0.5),
                    "whole class indices from 1 to the number of classes")
}
expect_error_like(expand_correlation(classes, numeric(), 0.5), "at least one member")
expect_error_like(expand_correlation(classes, c(TRUE, FALSE), 0.5), "numeric vector, a factor")
# Names need dimension names, and each must be one of them.
expect_error_like(expand_correlation(classes, c("a", "b"), 0.5), "must have dimension names")
expect_error_like(expand_correlation(named, c("a", "c"), 0.5), "does not have: c")
expect_error_like(expand_correlation(named, factor(c("a", NA)), 0.5), "does not have: NA")
mismatched <- matrix(c(1, 0.3, 0.3, 1), 2, dimnames = list(c("a", "b"), c("b", "a")))
expect_error_like(expand_correlation(mismatched, c("a", "b"), 0.5), "must agree")
repeated <- matrix(c(1, 0.3, 0.3, 1), 2, dimnames = list(c("a", "a"), c("a", "a")))
expect_error_like(expand_correlation(repeated, c("a", "a"), 0.5), "must be unique")
# One value of within for every class, or one per class, each in [-1, 1].
expect_error_like(expand_correlation(classes, c(1, 2), c(0.5, 0.5, 0.5)), "one value per class")
expect_error_like(expand_correlation(classes, c(1, 2), 1.5), "within")
expect_error_like(expand_correlation(classes, c(1, 2), c(0.5, NA)), "within")
# The names of within are class names: every class needs one of them, and
# classes its dimension names.
for (bad_names in list(c(a = 0.5, c = 0.2), c(a = 0.5, a = 0.2), c(a = 0.5, 0.2))) {
  expect_error_like(expand_correlation(named, c(1, 2), bad_names),
                    "within has names, and none of them is the class: b")
}
expect_error_like(expand_correlation(classes, c(1, 2), c(a = 0.5, b = 0.2)),
                  "classes must have dimension names when within has names")
expect_error_like(expand_correlation(mismatched, c(1, 2), c(a = 0.5, b = 0.2)), "must agree")
expect_error_like(expand_correlation(named, c(1, 2), c(a = 0.5, b = 0.2, c = 0.1)),
                  "one value per class")
# Dimension names that disagree are refused only where names are matched.
stopifnot(identical(expand_correlation(mismatched, c(1, 1, 2), c(0.5, 0.2))$matrix, want))
