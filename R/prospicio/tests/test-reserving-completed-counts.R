suppressMessages(library(prospicio))
source(file.path(local({ f <- grep("^--file=", commandArgs(FALSE), value = TRUE); if (length(f)) dirname(sub("^--file=", "", f[1])) else file.path("R", "prospicio", "tests") }), "helper.R"))

# completed() of the methods on claim counts (reserving-v02.md decision 38
# item 19, #1249) on Friedland's XYZ Insurer: the disposal rate method's paid
# claims and closed counts and case outstanding development's paid and
# incurred claims, the step to ultimate one more age. The fits keep their
# completed triangles, so completed() needs no triangle. The Rust tests in
# validation/tests/reserving_completed_counts.rs check the numbers.

columns <- c("reported", "paid", "reported_counts", "closed_counts", "premium")
all_rows <- read.csv(validation("data", "friedland_xyz.csv"), comment.char = "#")
xyz <- function(first = 1998, last = 2008, max_age = 132) {
  rows <- all_rows[all_rows$origin >= first & all_rows$origin <= last &
                     all_rows$development <= max_age, ]
  triangle(rows, origin = "origin", development = "development", columns = columns)
}

reported <- c(1455, 1554, 1629, 2258, 2390, 1657, 1264, 1036)
cdf <- c(1.000, 1.000, 1.001, 1.002, 1.005, 1.013, 1.035, 1.131)
rates <- stats::setNames(c(0.244, 0.572, 0.704, 0.814, 0.910, 0.952, 0.982, 0.994), 12 * 1:8)
fit <- disposal_method(xyz(2001, 2008, 96), "closed_counts", "paid", reported * cdf,
                       disposal_rates = rates, severities = 2, tail_severity_from = 84,
                       trend = 0.05, base = 2008, factors = c(rep(0.670, 5), 0.750, 1, 1))
paid <- completed(fit)
counts <- completed(fit, response = "counts")
stopifnot(
  S7::S7_inherits(paid, completed_triangle),
  paid@has_tail_age, is.null(paid@prediction_error),
  all(paid@development == 12 * 1:9),
  near(unname(paid@values[, 9]), unname(fit@ultimate), rel = 1e-12),
  near(unname(counts@values[, 9]), unname(fit@ultimate_counts), rel = 1e-12),
  paid@status[8, 2] == "projected"
)
expect_error_like(completed(fit, response = "incurred"), "should be one of")

fit <- case_outstanding(xyz(), "paid", "reported", 1.10, paid_on_case = 2, case_on_case = 2)
paid <- completed(fit)
incurred <- completed(fit, response = "incurred")
stopifnot(
  near(unname(paid@values[, 12]), unname(fit@ultimate), rel = 1e-12),
  near(unname(incurred@values[, 12]), unname(fit@ultimate), rel = 1e-12),
  near(incurred@values[11, 2], paid@values[11, 2] + fit@case_outstanding[11, 2], rel = 1e-12)
)
