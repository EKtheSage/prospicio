library(prospicio)
source(file.path(local({ f <- grep("^--file=", commandArgs(FALSE), value = TRUE); if (length(f)) dirname(sub("^--file=", "", f[1])) else file.path("R", "prospicio", "tests") }), "helper.R"))

# The IFRS 17 groups in R (reserving-ifrs17-measurement.md, PR 5), as
# python/tests/test_reserving_ifrs17.py: the lists in and out, the
# reconciliations as data frames, the saved state and the errors. The Rust
# tests in validation/tests/reserving_ifrs17*.rs check the measurement
# against the standard's examples.

flat <- function(r) discount_curve(1, r)

example_1a <- function() {
  ifrs17_group(list(premiums = c(900, 0, 0), claims = rep(200, 3)), 120, flat(0.05))
}

# Example 1A: recognition and the first year.
g <- example_1a()
stopifnot(g@period == 0, near(g@balances$csm, 235.35, abs = 0.01))
stopifnot(identical(names(g@balances), c("present_value", "present_value_locked_in",
                                         "present_value_allocated", "risk_adjustment", "csm", "loss_component",
                                         "liability", "accumulated_oci")))
expected_now <- as_expected(g)
stopifnot(expected_now$premiums == 900, expected_now$claims == 200)
year <- roll_forward(g, as_expected(g), list(claims = rep(200, 2)), 80)
stopifnot(year$period == 1, g@period == 1)
stopifnot(near(year$closing$csm, 164.75, abs = 0.01), near(year$closing$liability, 616.63, abs = 0.01))
stopifnot(near(g@balances$csm, year$closing$csm))
stopifnot(near(year$profit, year$insurance_service_result - year$finance_expenses_in_profit))
stopifnot(is.data.frame(year$by_component), is.data.frame(year$by_coverage))
stopifnot("csm_recognised" %in% year$by_component$line)
stopifnot(identical(names(year$by_component), c("line", "present_value", "risk_adjustment", "csm")))
stopifnot(identical(names(year$by_coverage),
                    c("line", "excluding_loss_component", "loss_component", "incurred_claims")))
# Integer cash flows are accepted as numbers.
gi <- ifrs17_group(list(premiums = c(900L, 0L, 0L), claims = rep(200L, 3)), 120L, flat(0.05))
stopifnot(identical(gi@balances, example_1a()@balances))

# The saved state rolls on identically, and Python's format is written.
text <- ifrs17_to_json(g)
stopifnot(grepl('"format":"risk_rs.ifrs17_group"', gsub("\\s", "", text)))
copy <- ifrs17_from_json(text)
stopifnot(S7::S7_inherits(copy, ifrs17_group), identical(copy@balances, g@balances), copy@period == 1)
a <- roll_forward(copy, as_expected(copy), list(claims = 200), 40)
b <- roll_forward(ifrs17_from_json(text), as_expected(g), list(claims = 200), 40)
stopifnot(identical(a, b))
# The original group did not move.
stopifnot(g@period == 1)

# Timings and the options.
gt <- ifrs17_group(list(premiums = c(900, 0, 0), claims = rep(200, 3), claim_timing = "mid"),
                   120, flat(0.05), coverage_units = c(1, 2, 3), oci = TRUE)
yt <- roll_forward(gt, as_expected(gt), list(claims = rep(200, 2), claim_timing = "mid"), 80,
                   current_curve = flat(0.04))
stopifnot(is.finite(yt$other_comprehensive_income), is.finite(yt$closing$accumulated_oci))

# Unknown keys and timings are refused.
expect_error_like(ifrs17_group(list(premium = 1), 1, flat(0)), "unknown key")
expect_error_like(ifrs17_group(list(premiums = 1, premium_timing = "middle"), 1, flat(0)), "timing")
expect_error_like(ifrs17_group(list(premiums = 1), 1, 0.05), "discount_curve")
expect_error_like(ifrs17_from_json('{"format": "risk_rs.chain_ladder"}'), "not an IFRS 17")

# A PAA year.
p <- paa_group(1000, 100, c(1, 1))
year <- roll_forward(p, 1000, 100, 300, 200, 100, 10)
stopifnot(near(year$insurance_revenue, 500), near(year$insurance_service_expenses, 360))
stopifnot(is.data.frame(year$by_coverage), is.null(year$by_component))
copy <- ifrs17_from_json(ifrs17_to_json(p))
stopifnot(S7::S7_inherits(copy, paa_group), identical(copy@balances, p@balances))
stopifnot(identical(roll_forward(copy, 0, 0, 200, 300, 0, 0),
                    roll_forward(ifrs17_from_json(ifrs17_to_json(p)), 0, 0, 200, 300, 0, 0)))

# Reinsurance held follows its underlying group.
g <- example_1a()
held <- reinsurance_held(list(premiums = c(30, 0, 0), recoveries = rep(20, 3)), 5, flat(0),
                         underlying = list(g), shares = 0.1)
stopifnot(near(held@balances$asset, 0, abs = 1e-9), held@period == 0)
expect_error_like(roll_forward(held, as_expected(held), list(recoveries = rep(20, 2)), 3,
                               underlying = list(g)),
                  "has not been rolled forward over period 1")
invisible(roll_forward(g, as_expected(g), list(claims = rep(200, 2)), 80))
year <- roll_forward(held, as_expected(held), list(recoveries = rep(20, 2)), 3, underlying = list(g))
stopifnot(held@period == 1, year$period == 1, is.data.frame(year$by_component))
stopifnot(identical(names(year$loss_recovery),
                    c("opening", "losses", "reversals", "finance", "released", "closing")))
copy <- ifrs17_from_json(ifrs17_to_json(held))
stopifnot(S7::S7_inherits(copy, reinsurance_held), identical(copy@balances, held@balances))
expect_error_like(reinsurance_held(list(premiums = 1, recoveries = 1), 0, flat(0),
                                   underlying = list(g), shares = c(0.1, 0.2)),
                  "one share per underlying group")

# The Python doctest's quota share without underlying groups.
held <- reinsurance_held(list(premiums = c(300, 0, 0), recoveries = rep(90, 3)), 15, flat(0))
stopifnot(near(held@balances$csm, 15))
year <- roll_forward(held, as_expected(held), list(recoveries = rep(90, 2)), 10)
stopifnot(near(year$allocation, 100), near(year$net_expense, 10))
# Non-performance lowers the asset.
risky <- reinsurance_held(list(premiums = c(300, 0, 0), recoveries = rep(90, 3)), 15, flat(0),
                          default_probability = 0.05, loss_given_default = 0.5)
stopifnot(risky@balances$non_performance < 0 || risky@balances$non_performance > 0)
cat("test-reserving-ifrs17.R: ok\n")
