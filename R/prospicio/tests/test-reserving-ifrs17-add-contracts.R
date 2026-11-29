library(prospicio)
source(file.path(local({ f <- grep("^--file=", commandArgs(FALSE), value = TRUE); if (length(f)) dirname(sub("^--file=", "", f[1])) else file.path("R", "prospicio", "tests") }), "helper.R"))

# Contracts added to an IFRS 17 group within its cohort's year in R, as
# python/tests/test_reserving_ifrs17_add_contracts.py (B72(b), B73).
# validation/tests/reserving_ifrs17_add_contracts.rs works it by hand.

cover <- list(premiums = c(400, 0, 0, 0), claims = rep(80, 4))
quarterly <- function() {
  ifrs17_group(cover, 20, discount_curve(1, 0.04), coverage_units = rep(1, 4),
               period_years = 0.25)
}

# At recognition, at the group's curve: one group with the contracts.
g <- quarterly()
ifrs17_add_contracts(g, lapply(cover, function(v) v / 2), 10, discount_curve(1, 0.04),
                     rep(0.5, 4))
once <- ifrs17_group(lapply(cover, function(v) 1.5 * v), 30, discount_curve(1, 0.04),
                     coverage_units = rep(1, 4), period_years = 0.25)
stopifnot(near_abs(g@balances$csm, once@balances$csm, 1e-9),
          near_abs(g@balances$present_value, once@balances$present_value, 1e-9))

# After a quarter, at 6%: the next period's new-contracts line is the
# contracts' own measurement, and the locked-in curve is averaged.
g <- quarterly()
roll_forward(g, as_expected(g), lapply(cover, function(v) v[-1]), 15)
six <- discount_curve(1, 0.06)
ifrs17_add_contracts(g, cover, 20, six, rep(1, 4))
lc <- g@locked_in_curve
stopifnot(S7::S7_inherits(lc, discount_curve), length(lc@rates) > 4)
year <- roll_forward(g, as_expected(g), list(claims = c(160, 160, 80)), 25)
bc <- year$by_component
new <- bc[bc$line == "new_contracts", ]
pv <- -400 + 80 * sum(1.06^-(0.25 * (1:4)))
stopifnot(near_abs(new$present_value, pv, 1e-9), near_abs(new$risk_adjustment, 20, 1e-12),
          near_abs(new$csm, -(pv + 20), 1e-9))

# The state round-trips.
copy <- ifrs17_from_json(ifrs17_to_json(g))
stopifnot(identical(copy@balances, g@balances))

# A year on, the cohort is closed; lengths must match.
expect_error_like(ifrs17_add_contracts(quarterly(), cover, 20, six, rep(1, 3)), "coverage_units")
annual <- ifrs17_group(cover, 20, discount_curve(1, 0.04))
roll_forward(annual, as_expected(annual), lapply(cover, function(v) v[-1]), 15)
expect_error_like(ifrs17_add_contracts(annual, cover, 20, six, rep(1, 4)), "cohort's year")
