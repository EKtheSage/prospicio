library(prospicio)
source(file.path(local({ f <- grep("^--file=", commandArgs(FALSE), value = TRUE); if (length(f)) dirname(sub("^--file=", "", f[1])) else file.path("R", "prospicio", "tests") }), "helper.R"))

# The allocations of insurance finance income or expense under the OCI
# option in R, as python/tests/test_reserving_ifrs17_allocation.py: an
# effective yield and projected crediting rates (B132(a)), IFRS 17 Example
# 15. validation/tests/reserving_ifrs17_example_15.rs checks the example.

flat <- function(r) discount_curve(1, r)
example_15 <- list(premiums = c(1500, 0, 0), claims = c(0, 0, 1890))
revised <- list(premiums = c(1500, 0, 0), claims = c(0, 0, 1802))

profit <- function(y) {
  bc <- y$by_component
  y$finance_expenses_in_profit - bc$csm[bc$line == "finance_expenses"]
}

first_year <- function(g, crediting_rates = NULL) {
  roll_forward(g, list(premiums = 1500), list(claims = c(0, 1802)), 0,
               current_curve = flat(0.05), financial_revision = revised,
               crediting_rates = crediting_rates)
}

# Example 15A: the effective yield, 10% then 7.41%.
g <- ifrs17_group(example_15, 0, flat(0.10), oci = TRUE, allocation = "effective_yield")
stopifnot(near_abs(g@allocation_rates, rep(0.10, 3), 1e-12))
y1 <- first_year(g)
stopifnot(near_abs(profit(y1), 142, 0.5), near_abs(y1$closing$present_value_allocated, 1562, 0.5))
stopifnot(near_abs(g@allocation_rates, rep(0.07409, 2), 1e-5))
y2 <- roll_forward(g, list(), list(claims = 1802), 0, current_curve = flat(0.05))
stopifnot(near_abs(profit(y2), 116, 0.5))

# Example 15B: projected crediting rates times K.
g <- ifrs17_group(example_15, 0, flat(0.10), oci = TRUE, allocation = "projected_crediting",
                  crediting_rates = rep(0.08, 3))
y1 <- first_year(g, c(0.08, 0.08, 0.03))
stopifnot(near_abs((1 + g@allocation_rates[1]) / 1.08, 1.0184, 1e-4))
y2 <- roll_forward(g, list(), list(claims = 1802), 0, current_curve = flat(0.05))
y3 <- roll_forward(g, list(claims = 1802), list(claims = numeric(0)), 0)
stopifnot(near_abs(sapply(list(y1, y2, y3), profit), c(142, 156, 84), 0.5))
oci <- sum(sapply(list(y1, y2, y3), function(y) y$finance_expenses_in_oci))
stopifnot(near_abs(oci, 0, 1e-9))

# The saved state keeps the allocation.
h <- ifrs17_from_json(ifrs17_to_json(g))
stopifnot(identical(h@allocation_rates, g@allocation_rates), identical(h@balances, g@balances))

# The locked-in allocation is the default; the names and rates are checked.
g <- ifrs17_group(example_15, 0, flat(0.10), oci = TRUE)
stopifnot(length(g@allocation_rates) == 0)
expect_error_like(ifrs17_group(example_15, 0, flat(0.10), oci = TRUE, allocation = "constant"),
                  "effective_yield")
expect_error_like(ifrs17_group(example_15, 0, flat(0.10), allocation = "effective_yield"),
                  "OCI option")
expect_error_like(ifrs17_group(example_15, 0, flat(0.10), oci = TRUE,
                               allocation = "projected_crediting"), "crediting rates")
