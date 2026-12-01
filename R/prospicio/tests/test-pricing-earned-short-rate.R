library(prospicio)
source(file.path(local({ f <- grep("^--file=", commandArgs(FALSE), value = TRUE); if (length(f)) dirname(sub("^--file=", "", f[1])) else file.path("R", "prospicio", "tests") }), "helper.R"))

# Short-rate cancellations and audit adjustments (#1219): the hand-computed
# numbers of the library crate's validation tests, through the R functions.
windows <- calendar_windows(2023, 2024)

# 3,650 for 2023, cancelled on 1 July: 181 days elapsed, 184 unearned, so
# 1,810 earned pro rata and 1,840 unearned pro rata.
annual <- function(...) {
  earned_exposure("2023-01-01", "2024-01-01", 3650, windows, cancellation = "2023-07-01", ...)
}

# A table and the shares it reads.
tab <- short_rate_table(c(0, 0.5, 1), c(0.1, 0.6, 1))
stopifnot(inherits(tab, "short_rate_table"), identical(tab$elapsed, c(0, 0.5, 1)))
stopifnot(near_abs(short_rate_earned_share(tab, 0.25), 0.35, 1e-15))
stopifnot(short_rate_earned_share(tab, c(-3, 0, 1, 7)) == c(0.1, 0.1, 1, 1))

# The share kept by a penalty and by a table.
stopifnot(short_rate_retained(0.1, 0.3) == 0.1, short_rate_retained(0, 0.9) == 0)
# 40% earned when 25% of the term has run keeps a fifth of the 75% unearned.
t2 <- short_rate_table(c(0, 0.25, 1), c(0.1, 0.4, 1))
stopifnot(near_abs(short_rate_retained(t2, 0.25), 0.2, 1e-15), short_rate_retained(t2, 1) == 0)
flat <- short_rate_table(c(0, 1), c(0, 1))
stopifnot(short_rate_retained(flat, 0.4) == 0)
expect_error_like(short_rate_retained(t2, NaN), "finite")
for (bad in c(-0.1, 1.5, Inf)) {
  expect_error_like(short_rate_retained(bad, 0.3), "penalty")
  expect_error_like(annual(short_rate = bad), "penalty")
}

# Invalid tables: decreasing earned shares, below pro rata, and the shape.
expect_error_like(short_rate_table(c(0, 0.5, 1), c(0.5, 0.4, 1)), "decrease")
expect_error_like(short_rate_table(c(0, 0.5, 1), c(0, 0.3, 1)), "less than pro rata")
expect_error_like(short_rate_table(0, 0.1), "at least two knots")
expect_error_like(short_rate_table(c(0.1, 1), c(0.2, 1)), "not 0")
expect_error_like(short_rate_table(c(0, 1), c(0, 0.9)), "not (1, 1)")
expect_error_like(short_rate_table(c(0, 0.5, 0.5, 1), c(0.1, 0.6, 0.7, 1)), "do not increase")
expect_error_like(short_rate_table(c(0, 0.5, 1), c(0.1, 1.2, 1)), "outside")
expect_error_like(short_rate_table(c(0, 1), c(0, 0.5, 1)), "differ in length")

# A ten percent penalty keeps a tenth of the unearned.
t <- annual(short_rate = 0.1)
stopifnot(near_abs(t$written[1], 1994, 1e-12), near_abs(t$earned[1], 1994, 1e-12))
stopifnot(near_abs(t$unearned[1], 0, 1e-9), all(t$in_force == 0))
stopifnot(t$written[2] == 0, t$earned[2] == 0)
stopifnot(identical(annual(short_rate = list(0.1)), t))
p <- earned_exposure("2023-01-01", "2024-01-01", 3650, windows, kind = "policy",
                     cancellation = "2023-07-01", short_rate = 0.1)
stopifnot(near_abs(p$written[1], 1994, 1e-12), near_abs(p$earned[1], 1994, 1e-12))

# A penalty of one returns nothing.
t <- annual(short_rate = 1)
stopifnot(near_abs(t$written[1], 3650, 1e-12), near_abs(t$earned[1], 3650, 1e-12))

# A penalty of zero is the pro-rata cancellation, exactly, for every method.
stopifnot(near_abs(annual()$written[1], 1810, 1e-12))
for (method in c("daily", "half_month", "twenty_fourths")) {
  want <- annual(method = method)
  for (rate in list(0, list(0), list(NULL), NA_real_)) {
    stopifnot(identical(annual(method = method, short_rate = rate), want))
  }
}

# A custom table: earned share 0.1 + t up to half the term, so the insurer
# earns the pro-rata 1,810 plus 365.
t <- annual(short_rate = list(tab))
stopifnot(near_abs(t$written[1], 2175, 1e-9), near_abs(t$earned[1], 2175, 1e-9))
stopifnot(near_abs(t$unearned[1], 0, 1e-9))
# A table that never earns more than pro rata is the pro-rata cancellation.
stopifnot(identical(annual(short_rate = list(flat)), annual()))

# An endorsed policy cancelled short rate in the next year: 400 for the year
# from 1 July 2023 (366 days), 800 from 1 October, cancelled on 1 March 2024.
t <- earned_exposure("2023-07-01", "2024-07-01", 400, windows,
                     changes = data.frame(policy = 1, date = "2023-10-01", amount = 800),
                     cancellation = "2024-03-01", short_rate = 0.1)
unearned <- 800 * 122 / 366
written_2023 <- 400 + 400 * 274 / 366
earned_2023 <- (400 * 92 + 800 * 92) / 366
stopifnot(near_abs(t$written[1], written_2023, 1e-10), near_abs(t$earned[1], earned_2023, 1e-10))
stopifnot(near_abs(t$unearned[1], written_2023 - earned_2023, 1e-10))
stopifnot(near_abs(t$written[2], -0.9 * unearned, 1e-10))
stopifnot(near_abs(t$earned[2], 800 * 60 / 366 + 0.1 * unearned, 1e-10))
stopifnot(near_abs(t$unearned[2], 0, 1e-9), t$in_force[2] == 0)

# A book mixing a pro-rata, a short-rate and no cancellation.
t <- earned_exposure(rep("2023-01-01", 3), rep("2024-01-01", 3), rep(3650, 3), windows,
                     label = c("pro rata", "penalty", "never"),
                     cancellation = c("2023-07-01", "2023-07-01", NA),
                     short_rate = c(NA, 0.1, NA))
first <- t[t$from == as.Date("2023-01-01"), ]
stopifnot(near_abs(first$written[first$label == "pro rata"], 1810, 1e-12))
stopifnot(near_abs(first$written[first$label == "penalty"], 1994, 1e-12))
stopifnot(near_abs(first$written[first$label == "never"], 3650, 1e-12))
# A list mixes penalties, tables and none.
t <- earned_exposure(rep("2023-01-01", 3), rep("2024-01-01", 3), rep(3650, 3), windows,
                     label = c("a", "b", "c"), cancellation = rep("2023-07-01", 3),
                     short_rate = list(NULL, 0.1, tab))
first <- t[t$from == as.Date("2023-01-01"), ]
stopifnot(near_abs(first$written, c(1810, 1994, 2175), 1e-9))

# Errors name the policy.
args <- list(c("2023-01-01", "2023-01-01"), c("2024-01-01", "2024-01-01"), c(10, 10), windows)
expect_error_like(do.call(earned_exposure, c(args, list(cancellation = c("2023-07-01", NA),
                                                        short_rate = c(NA, 0.1)))),
                  "policy 2: a short rate needs a cancellation date")
expect_error_like(do.call(earned_exposure, c(args, list(cancellation = c("2023-07-01", "2023-07-01"),
                                                        short_rate = 0.1))),
                  "short_rate has 1 entries for 2 policies")
expect_error_like(do.call(earned_exposure, c(args, list(cancellation = c("2023-07-01", "2024-02-01"),
                                                        short_rate = c(0.1, 0.1)))), "policy 2")
expect_error_like(do.call(earned_exposure, c(args, list(cancellation = c("2023-07-01", NA),
                                                        short_rate = list("ten percent", NULL)))),
                  "a short rate must be")

# in_force_amount is unchanged by the kind of cancellation.
stopifnot(in_force_amount("2023-01-01", "2024-01-01", 3650, "2023-06-30",
                          cancellation = "2023-07-01") == 3650)
stopifnot(in_force_amount("2023-01-01", "2024-01-01", 3650, "2023-07-01",
                          cancellation = "2023-07-01") == 0)

# Audits: a deposit premium of 1,000 for 2023 audited by +150 on 15 March
# 2024 and -80 on 31 January 2024.
audits <- data.frame(policy = c(1, 1), date = c("2024-03-15", "2024-01-31"), amount = c(150, -80))
w3 <- calendar_windows(2023, 2025)
run <- function(audits, ...) earned_exposure("2023-01-01", "2024-01-01", 1000, w3, audits = audits, ...)
for (method in c("daily", "half_month")) {
  t <- run(audits, method = method)
  stopifnot(near_abs(t$written[1], 1000, 1e-12), near_abs(t$earned[1], 1000, 1e-9))
  stopifnot(near_abs(t$unearned[1], 0, 1e-9))
  # Both audits fall in 2024: never unearned, never in force.
  stopifnot(near_abs(t$written[2], 70, 1e-12), near_abs(t$earned[2], 70, 1e-12))
  stopifnot(near_abs(t$unearned[2], 0, 1e-9), t$in_force[2] == 0)
  stopifnot(t$written[3] == 0, t$earned[3] == 0)
}
# Both sides of the valuation date: as of 1 March 2024 only January is known.
t <- run(audits, valuation = "2024-03-01")
stopifnot(near_abs(t$written[2], -80, 1e-12), near_abs(t$earned[2], -80, 1e-12))
p <- run(audits, kind = "policy")
stopifnot(near_abs(p$written[1], 1070, 1e-12), near_abs(p$earned[1], 1070, 1e-9))
p <- run(audits, kind = "policy", valuation = "2024-03-01")
stopifnot(near_abs(p$written[1], 920, 1e-12), near_abs(p$earned[1], 920, 1e-9))
stopifnot(near_abs(p$unearned[1], 0, 1e-9))
p <- run(audits, kind = "policy", valuation = "2023-07-01")
stopifnot(near_abs(p$written[1], 1000, 1e-12), near_abs(p$earned[1], 1000 * 181 / 365, 1e-9))
stopifnot(near_abs(p$unearned[1], 1000 * 184 / 365, 1e-9))
# Dates as Date objects.
da <- data.frame(policy = 1, date = as.Date("2024-03-15"), amount = 150)
stopifnot(near_abs(run(da, kind = "policy")$written[1], 1150, 1e-12))

# An audit of a short-rate cancelled policy: 2,000 for the year from 1 April
# 2023 (366 days), cancelled 1 October with a 10% penalty, +40 on 31 December.
t <- earned_exposure("2023-04-01", "2024-04-01", 2000, windows, kind = "policy",
                     cancellation = "2023-10-01", short_rate = 0.1,
                     audits = data.frame(policy = 1, date = "2023-12-31", amount = 40))
kept <- 2000 - 0.9 * 2000 * 183 / 366
stopifnot(near_abs(t$written[1], kept + 40, 1e-9), near_abs(t$earned[1], kept + 40, 1e-9))

# Bad audits are refused.
bad <- function(date, amount, policy = 1) {
  run(data.frame(policy = policy, date = date, amount = amount))
}
expect_error_like(bad("2022-12-31", 10), "before the effective date")
expect_error_like(bad("2024-03-15", NaN), "finite")
expect_error_like(bad("2024-03-15", Inf), "finite")
expect_error_like(bad("2024-03-15", 10, policy = 2), "an audit names policy 2, and there are 1")
expect_error_like(bad("2024-03-15", 10, policy = 0), "an audit names policy 0, and there are 1")
expect_error_like(bad("2024-03-15", 10, policy = 1.5), "whole number")
expect_error_like(bad("2024-03-15", 10, policy = NA_real_), "missing value")
expect_error_like(bad("2024-03-15", 10, policy = "1"), "position of the policy")

# A factor's codes are not its labels: factor("2") would be policy 1, so it is
# refused, while the number 2 books to the second policy.
two <- function(audits) {
  earned_exposure(rep("2023-01-01", 2), rep("2024-01-01", 2), c(1000, 1000), w3,
                  kind = "policy", label = c("A", "B"), audits = audits)
}
base <- two(NULL)
t <- two(data.frame(policy = 2, date = "2024-03-15", amount = 50))
stopifnot(identical(t$written[t$label == "A"], base$written[base$label == "A"]))
stopifnot(near_abs(sum(t$written[t$label == "B"]) - sum(base$written[base$label == "B"]), 50, 1e-12))
expect_error_like(two(data.frame(policy = factor("2"), date = "2024-03-15", amount = 50)),
                  "not factor")
# Misnamed or missing columns are refused, not ignored, even with no rows.
expect_error_like(two(data.frame(id = 1, when = "2024-03-15", delta = 50)),
                  "missing: policy, date, amount; unknown: id, when, delta")
expect_error_like(two(data.frame(policy = 1, date = "2024-03-15", amount = 50, note = "x")),
                  "unknown: note")
expect_error_like(two(data.frame(id = numeric(), when = character(), delta = numeric())), "missing")
expect_error_like(two(list(policy = 1, date = "2024-03-15", amount = 50)), "data frame")
expect_error_like(earned_exposure("2023-01-01", "2024-01-01", 1000, w3,
                                  changes = data.frame(policy = factor("1"), date = "2023-06-01",
                                                       amount = 2000)),
                  "the changes' policy")

# A table whose knots are stored as integers is the same table.
whole <- structure(list(elapsed = c(0L, 1L), earned = c(0L, 1L)), class = "short_rate_table")
stopifnot(identical(annual(short_rate = list(whole)), annual(short_rate = list(flat))))
stopifnot(short_rate_earned_share(whole, 0.5) == 0.5, short_rate_retained(whole, 0.5) == 0)
# A table earning everything at once keeps the whole premium on cancellation,
# not the pro-rata 1,810 a dropped table would give.
all_at_once <- structure(list(elapsed = c(0L, 1L), earned = c(1L, 1L)), class = "short_rate_table")
stopifnot(near_abs(annual(short_rate = list(all_at_once))$written[1], 3650, 1e-9))
bad_tab <- all_at_once
bad_tab$earned <- c(NA_integer_, 1L)
expect_error_like(annual(short_rate = list(bad_tab)), "without NA")
bad_tab$earned <- c("0", "1")
expect_error_like(annual(short_rate = list(bad_tab)), "numbers")
# The core reads integer knots too, should a caller pass them past the wrapper.
direct <- function(elapsed, earned) {
  prospicio:::rust_result(prospicio:::earned_exposure_rust(
    "2023-01-01", "2024-01-01", 3650, format(windows, "%Y-%m-%d"), "calendar", "daily", "",
    character(), numeric(), character(), numeric(), "2023-07-01",
    NaN, list(elapsed), list(earned), numeric(), character(), numeric()))
}
stopifnot(near_abs(direct(c(0L, 1L), c(1L, 1L))$written[1], 3650, 1e-9))
stopifnot(near_abs(direct(c(0, 1), c(1, 1))$written[1], 3650, 1e-9))
expect_error_like(direct(c("0", "1"), c(1, 1)), "numbers")
cat("ok\n")
