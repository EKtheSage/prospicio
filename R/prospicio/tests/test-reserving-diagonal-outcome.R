suppressMessages(library(prospicio))
source(file.path(local({ f <- grep("^--file=", commandArgs(FALSE), value = TRUE); if (length(f)) dirname(sub("^--file=", "", f[1])) else file.path("R", "prospicio", "tests") }), "helper.R"))

# The outcome of a new diagonal (issue #1388, docs/design/reserving-v02.md
# decision 41): diagonal_outcome() on two completed triangles, the R wrapper
# of validation/tests/reserving_diagonal_outcome.rs, on the same hand values.

opening_rows <- data.frame(
  year = c(2020, 2020, 2020, 2021, 2021, 2022),
  age = c(12, 24, 36, 12, 24, 12),
  paid = c(100, 150, 165, 110, 170, 120)
)
closing_rows <- rbind(opening_rows, data.frame(
  year = c(2020, 2021, 2022, 2023),
  age = c(48, 36, 24, 12),
  paid = c(170, 180, 175, 130)
))
with_premium <- function(rows) {
  rows$premium <- 200 + 20 * (rows$year - 2020)
  rows
}
tri <- function(rows) {
  triangle(with_premium(rows), "year", "age", c("paid", "premium"))
}
f1 <- 320 / 210

before <- tri(opening_rows)
after <- tri(closing_rows)
out <- diagonal_outcome(completed(chain_ladder(before, "paid"), before, "paid"),
                        completed(chain_ladder(after, "paid"), after, "paid"))
stopifnot(identical(out@column, "paid"))
stopifnot(identical(out@origins, c("2020", "2021", "2022")))
stopifnot(identical(unname(out@closing_age), c(48L, 36L, 24L)))
stopifnot(near(unname(out@expected), c(0, 17, 120 * (f1 - 1))))
stopifnot(near(unname(out@actual), c(5, 10, 55)))
stopifnot(near(unname(out@actual_less_expected), c(5, -7, 55 - 120 * (f1 - 1))))
stopifnot(near(unname(out@cdr), unname(out@opening_ultimate - out@closing_ultimate)))
stopifnot(near(out@cdr[["2020"]], -5))
stopifnot(near(out@totals[["actual"]], 70))
stopifnot(near(out@totals[["cdr"]], sum(out@cdr)))
frame <- as.data.frame(out)
stopifnot(nrow(frame) == 3, near(frame$cdr, unname(out@cdr)))

# Bornhuetter-Ferguson expects its reserve to emerge by the pattern.
bf <- function(t) completed(bornhuetter_ferguson(t, "paid", "premium", apriori = 0.8), t, "paid")
out <- diagonal_outcome(bf(before), bf(after))
stopifnot(near(unname(out@expected), c(0, 16, 60)))

# With a tail and no 48-month cell, 2020 expects the whole tail and has no
# actual, which the totals of actual and expected leave out.
no_age <- tri(closing_rows[closing_rows$age != 48, ])
tailed <- function(t) completed(chain_ladder(t, "paid", tail = 1.05), t, "paid")
out <- diagonal_outcome(tailed(before), tailed(no_age))
stopifnot(is.na(out@actual[["2020"]]), is.na(out@actual_less_expected[["2020"]]))
stopifnot(near(out@expected[["2020"]], 8.25))
stopifnot(near(out@totals[["expected"]], 17 + 120 * (f1 - 1)))

# The closing triangle must be valued after the opening one.
expect_error_like(
  diagonal_outcome(completed(chain_ladder(after, "paid"), after, "paid"),
                   completed(chain_ladder(before, "paid"), before, "paid")),
  "not after"
)
