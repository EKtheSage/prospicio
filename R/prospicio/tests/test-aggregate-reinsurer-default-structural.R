library(prospicio)
source(file.path(local({ f <- grep("^--file=", commandArgs(FALSE), value = TRUE); if (length(f)) dirname(sub("^--file=", "", f[1])) else file.path("R", "prospicio", "tests") }), "helper.R"))

# Structural reinsurer default (structural_reinsurer(), structural_panel(),
# structural_panel_line(), apply_structural_panel(),
# structural_panel_by_reinsurer() and their term versions, #1242): a
# reinsurer fails when its share of the industry's loss exceeds its capital.
# The expected values are worked by hand from
# docs/design/reinsurer-default-structural.md or copied from the Rust doc
# example, not from the binding; then the arguments R would coerce, which
# the wrappers refuse.
col <- function(pd, ...) marginal(pd, list(...))@draws
one_layer <- function(losses) {
  apply_tower(reinsurance_tower(list(xol_layer("10x10", 10, 10))), losses)
}
sole <- function(r) structural_panel_line(structural_panel(list(r)), r@name, "10x10", 1)

# The Rust doc example: Re A owes 0.1 * 800 > 50 in the third year alone
# and recovers a quarter of the ceded 10.
years <- apply_tower(reinsurance_tower(list(xol_layer("10 xs 10", 10, 10))), c(5, 25, 25))
panel <- structural_panel_line(
  structural_panel(list(structural_reinsurer("Re A", 0.1, 50, 0.25))), "Re A", "10 xs 10", 1
)
after <- apply_structural_panel(panel, years, c(100, 100, 800))
stopifnot(identical(col(after, "credit_loss", "10 xs 10"), c(0, 0, 7.5)))
stopifnot(identical(col(after, "recovered", "10 xs 10"), c(0, 10, 2.5)))
stopifnot(identical(col(after, "net_after_default", "retained"), c(5, 15, 22.5)))
stopifnot(identical(col(after, "ceded", "10 xs 10"), col(years, "ceded", "10 xs 10")))
# An integer industry loss is the same loss.
stopifnot(identical(draw_matrix(apply_structural_panel(panel, years, c(100L, 100L, 800L))),
                    draw_matrix(after)))

# Fixed recovery with collateral: (1 - 0.25) (10 - 4) = 4.5. Pro-rata
# estate: min(0.8 * 50 / 100, 1) = 0.4, so (1 - 0.4) * 10 = 6.
years <- one_layer(c(25, 25))
fixed <- sole(structural_reinsurer("Re A", 0.1, 50, 0.25, collateral = 4))
stopifnot(identical(col(apply_structural_panel(fixed, years, c(400, 1000)), "credit_loss", "10x10"),
                    c(0, 4.5)))
pro_rata <- sole(structural_reinsurer("Re A", 0.1, 50, 0.8, pro_rata_estate = TRUE))
near(col(apply_structural_panel(pro_rata, years, c(400, 1000)), "credit_loss", "10x10"), c(0, 6))

# Split lines: Re A (0.6) fails in year 2, Re B (0.4, collateral 1) never.
split <- structural_panel(list(
  structural_reinsurer("Re A", 0.1, 50, 0.5),
  structural_reinsurer("Re B", 0.2, 500, 0.5, collateral = 1)
))
split <- structural_panel_line(split, c("Re A", "Re B"), "10x10", c(0.6, 0.4))
stopifnot(identical(split@reinsurer_names, c("Re A", "Re B")))
near(col(apply_structural_panel(split, years, c(400, 1000)), "credit_loss", "10x10"), c(0, 3))
by <- structural_panel_by_reinsurer(split, years, c(400, 1000))
stopifnot(identical(by@dims, c("kind", "reinsurer")))
stopifnot(identical(col(by, "default", "Re A"), c(0, 1)))
stopifnot(identical(col(by, "default", "Re B"), c(0, 0)))
near(col(by, "exposure", "Re B"), c(3, 3))
near(col(by, "credit_loss", "Re A"), c(0, 3))

# Default is strict: 0.5 * 100 is exactly 50, not above the capital; one ulp
# more of industry loss is. No capital fails on any positive loss.
three <- one_layer(c(25, 25, 25))
exact <- sole(structural_reinsurer("Re A", 0.5, 50, 0))
stopifnot(identical(col(structural_panel_by_reinsurer(exact, three, c(100, 100 + 2^-46, 0)),
                        "default", "Re A"), c(0, 1, 0)))
broke <- sole(structural_reinsurer("Re A", 0.5, 0, 0))
stopifnot(identical(col(structural_panel_by_reinsurer(broke, three, c(0, 1e-300, 5)),
                        "default", "Re A"), c(0, 1, 1)))

# A labelled result: the new components get an empty label, and the
# exposure sums the layer's ceded loss across the labels (5 + 2).
events <- with_labels(events_from_years(list(c(15, 12), 25)),
                      list(peril = c("wind", "flood", "wind")))
labelled <- apply_tower(reinsurance_tower(list(xol_layer("10x10", 10, 10))), events)
after <- apply_structural_panel(sole(structural_reinsurer("Re A", 0.1, 50, 0)), labelled, c(600, 0))
stopifnot(identical(after@dims, c("kind", "layer", "peril")))
stopifnot(identical(col(after, "credit_loss", "10x10", ""), c(7, 0)))

# A term of two paths of two years: path 1 cedes 5 then 10, path 2 cedes 10
# then 5. The industry loss is path-major: path 1 fails in year 1, path 2
# in year 2; collateral of 3 is used up.
term <- apply_tower_term(
  reinsurance_tower(list(xol_layer("10x10", 10, 10))),
  list(events_from_years(list(15, 25)), events_from_years(list(25, 15)))
)
held <- sole(structural_reinsurer("Re A", 0.1, 50, 0, collateral = 3))
after <- apply_structural_panel_term(held, term, 2, c(600, 0, 0, 600))
stopifnot(identical(col(after, "credit_loss", "10x10", 1L), c(2, 0)))
stopifnot(identical(col(after, "credit_loss", "10x10", 2L), c(10, 2)))
by <- structural_panel_by_reinsurer_term(held, term, 2L, c(600, 0, 0, 600))
stopifnot(identical(by@dims, c("kind", "reinsurer", "year")))
stopifnot(identical(col(by, "default", "Re A", 1L), c(1, 0)))
stopifnot(identical(col(by, "default", "Re A", 2L), c(1, 1)))
moved <- structural_panel_by_reinsurer_term(held, term, 2, c(0, 0, 600, 0))
stopifnot(identical(col(moved, "default", "Re A", 1L), c(0, 1)))

# The properties, and a lone reinsurer given without a list.
r <- structural_reinsurer("Re A", 0.1, 50L, 0.8, collateral = 2L, pro_rata_estate = TRUE)
stopifnot(identical(list(r@name, r@market_share, r@capital, r@recovery, r@collateral,
                         r@pro_rata_estate),
                    list("Re A", 0.1, 50, 0.8, 2, TRUE)))
stopifnot(identical(structural_reinsurer("Re B", 0.1, 50, 0.8)@pro_rata_estate, FALSE))
stopifnot(identical(structural_panel(r)@reinsurer_names, "Re A"))
stopifnot(identical(structural_panel(list(r))@reinsurers[[1]]@collateral, 2))
stopifnot(identical(capture.output(print(r)),
                    "<structural_reinsurer> Re A: market share 0.1, capital 50, recovery 0.8, collateral 2, pro-rata estate"))

# Rust's checks.
expect_error_like(structural_reinsurer("", 0.1, 50, 0.2), "needs a name")
expect_error_like(structural_reinsurer("Re A", 1.5, 50, 0.2), "market_share")
expect_error_like(structural_reinsurer("Re A", 0.1, -1, 0.2), "capital")
expect_error_like(structural_reinsurer("Re A", 0.1, Inf, 0.2), "capital")
expect_error_like(structural_reinsurer("Re A", 0.1, 50, 1.1), "recovery")
expect_error_like(structural_reinsurer("Re A", 0.1, 50, 0.2, collateral = -1), "collateral")
a <- structural_reinsurer("Re A", 0.1, 50, 0.2)
expect_error_like(structural_panel(list()), "at least one reinsurer")
expect_error_like(structural_panel(list(a, structural_reinsurer("Re A", 0.2, 5, 0.1))),
                  "names must be unique")
expect_error_like(structural_panel(list(reinsurer("Re A", 0.1, 0.2))),
                  "reinsurers must all be structural_reinsurer objects")
expect_error_like(structural_panel("Re A"), "structural_reinsurer objects")
expect_error_like(structural_panel_line(structural_panel(a), "Re Z", "10x10", 1), "no reinsurer")
expect_error_like(structural_panel_line(structural_panel(a), "Re A", "", 1), "layer name")
expect_error_like(structural_panel_line(structural_panel(a), "Re A", "10x10", 1.5), "line")
expect_error_like(structural_panel_line(structural_panel(a), "Re A", "10x10", c(0.5, 0.5)),
                  "already has a line")
expect_error_like(structural_panel_line(structural_panel(a), c("Re A", "Re A"), "10x10",
                                        c(1, 1, 1)), "equal lengths or length 1")
p <- sole(a)
expect_error_like(apply_structural_panel(p, years, c(1)), "2 simulated years")
expect_error_like(apply_structural_panel(p, years, c(1, -1)), "finite and non-negative")
expect_error_like(apply_structural_panel(p, years, c(1, Inf)), "finite and non-negative")
expect_error_like(apply_structural_panel(p, term, c(1, 1, 1, 1)), "apply_term")
expect_error_like(apply_structural_panel_term(p, years, 1, c(1, 1)), "apply_term takes a term")
expect_error_like(apply_structural_panel_term(p, term, 0, numeric(0)), "at least one year")
expect_error_like(apply_structural_panel_term(p, term, 1.5, c(1, 1, 1, 1)), "whole number")
expect_error_like(apply_structural_panel_term(p, term, -1, c(1, 1, 1, 1)), "whole number")
expect_error_like(structural_panel_by_reinsurer_term(p, term, 2, c(1, 1, 1)), "path-year")
expect_error_like(apply_structural_panel(p, "years", c(1, 1)), "predictive_distribution")
expect_error_like(apply_structural_panel(panel_line(reinsurer_panel(list(reinsurer("Re A", 0, 0))),
                                                    "Re A", "10x10", 1), years, c(1, 1)),
                  "panel must be a structural_panel")

# What R would coerce is refused, not read: a factor as its level codes, a
# matrix flattened, a character or logical value, NA, NaN, several values
# where one is due, and a number or string where TRUE or FALSE is due.
for (bad in list(factor("0.1"), "0.1", TRUE, NA_real_, NaN, c(0.1, 0.2), matrix(0.1),
                 array(0.1, c(1, 1, 1)), numeric(0))) {
  expect_error_like(structural_reinsurer("Re A", bad, 50, 0.2), "market_share must be a single number")
  expect_error_like(structural_reinsurer("Re A", 0.1, bad, 0.2), "capital must be a single number")
  expect_error_like(structural_reinsurer("Re A", 0.1, 50, bad), "recovery must be a single number")
  expect_error_like(structural_reinsurer("Re A", 0.1, 50, 0.2, collateral = bad),
                    "collateral must be a single number")
  expect_error_like(apply_structural_panel_term(p, term, bad, c(1, 1, 1, 1)),
                    "n_years must be a single number")
}
for (bad in list(1, 0L, "TRUE", NA, c(TRUE, FALSE), matrix(TRUE), logical(0))) {
  expect_error_like(structural_reinsurer("Re A", 0.1, 50, 0.2, pro_rata_estate = bad),
                    "pro_rata_estate must be TRUE or FALSE")
}
for (bad in list(1, NA_character_, c("Re A", "Re B"), factor("Re A"), character(0))) {
  expect_error_like(structural_reinsurer(bad, 0.1, 50, 0.2), "name must be a single string")
}
for (bad in list(factor(c("1", "2")), c("1", "2"), c(TRUE, FALSE), c(1, NA), c(1, NaN))) {
  expect_error_like(apply_structural_panel(p, years, bad), "industry_loss must be a numeric vector")
  expect_error_like(structural_panel_by_reinsurer(p, years, bad), "industry_loss must be a numeric vector")
}
# Raw bytes and text are not numbers either, on every path.
for (bad in list(as.raw(c(0, 1)), charToRaw("01"), "01", c(TRUE, FALSE))) {
  expect_error_like(apply_structural_panel_term(p, term, 2, c(bad, bad)),
                    "industry_loss must be a numeric vector")
  expect_error_like(structural_panel_by_reinsurer_term(p, term, 2, c(bad, bad)),
                    "industry_loss must be a numeric vector")
}
expect_error_like(apply_structural_panel(p, years, as.raw(c(0, 1, 2))), "industry_loss must be a numeric vector")
expect_error_like(structural_reinsurer("Re A", as.raw(1), 50, 0.2), "market_share must be a single number")
for (bad in list("0.5", TRUE, as.raw(1), NA_real_)) {
  expect_error_like(structural_panel_line(structural_panel(a), "Re A", "10x10", bad), "line must be")
}
expect_error_like(structural_panel_line(structural_panel(a), as.raw(1), "10x10", 1),
                  "reinsurer must be a character vector")
for (bad in list(matrix(c(1, 1), 1, 2), array(c(1, 1), c(2, 1, 1)))) {
  expect_error_like(apply_structural_panel(p, years, bad), "not a matrix or array")
  expect_error_like(structural_panel_by_reinsurer_term(p, term, 2, bad), "not a matrix or array")
}
expect_error_like(structural_panel_line(structural_panel(a), "Re A", "10x10", factor("1")),
                  "line must be a numeric vector")
expect_error_like(structural_panel_line(structural_panel(a), "Re A", "10x10", matrix(1)),
                  "not a matrix or array")
expect_error_like(structural_panel_line(structural_panel(a), factor("Re A"), "10x10", 1),
                  "reinsurer must be a character vector")
expect_error_like(structural_panel_line(structural_panel(a), "Re A", NA_character_, 1),
                  "layer must be a character vector")
