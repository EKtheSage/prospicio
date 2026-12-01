library(prospicio)
source(file.path(local({ f <- grep("^--file=", commandArgs(FALSE), value = TRUE); if (length(f)) dirname(sub("^--file=", "", f[1])) else file.path("R", "prospicio", "tests") }), "helper.R"))

# Large deductible and participating dividend plans (#1219): the numbers the
# library crate's unit and validation tests assert, through the R functions.
years <- c(0, 10, 30, 50, 70, 90, 120, 150, 200, 280)
big_e <- 100

# An aggregate limit of 0 is the guaranteed-cost premium.
q <- deductible_quote(years, big_e, 0, 30, loss_conversion = 1.1, tax_multiplier = 1.03)
stopifnot(identical(names(q), c("entry_ratio", "per_occurrence_excess", "aggregate_excess",
                                "insurer_loss", "reimbursement", "billed", "uncollectible",
                                "premium", "insured_cost", "guaranteed_cost")))
stopifnot(near(q$guaranteed_cost, 1.03 * 130, 1e-14), near(q$premium, q$guaranteed_cost, 1e-14))
stopifnot(q$reimbursement == 0, q$billed == 0, near(q$insurer_loss, big_e, 1e-15), q$entry_ratio == 0)

# No aggregate limit and no deductible: the plan that never binds, e - (c - 1) E.
q <- deductible_quote(years, big_e, Inf, 30, loss_conversion = 1.1)
stopifnot(near(q$premium, 30 - 0.1 * big_e, 1e-13), q$insurer_loss == 0, is.infinite(q$entry_ratio))
stopifnot(near(q$reimbursement, big_e, 1e-13))

# A Table M quote against the direct expectation over the ten years.
for (m in c(0, 25, 60, 120, 300, Inf)) {
  q <- deductible_quote(years, big_e, m, 30, loss_conversion = 1.1, tax_multiplier = 1.03)
  reimbursement <- mean(pmin(years, m))
  excess <- mean(pmax(years - m, 0))
  stopifnot(near(q$reimbursement, reimbursement, 1e-12, 1e-12), near(q$aggregate_excess, excess, 1e-12, 1e-12))
  stopifnot(q$per_occurrence_excess == 0, near(q$insurer_loss, big_e - reimbursement, 1e-12, 1e-12))
  stopifnot(near(q$billed, 1.1 * reimbursement, 1e-12, 1e-12))
  stopifnot(near(q$premium, 1.03 * (30 + big_e - 1.1 * reimbursement), 1e-12))
  stopifnot(near(q$insured_cost, q$premium + q$billed, 1e-14))
}

# A Table L: each year's claims held to 40 per occurrence, with the credit
# loading on the bill (the validation test's sample).
claims <- list(numeric(), 5, c(12, 60), c(30, 30, 95), 150, c(8, 9, 10, 41), c(200, 3), c(25, 39))
ground_up <- vapply(claims, sum, 0)
limited <- vapply(claims, function(y) sum(pmin(y, 40)), 0)
e_ground <- mean(ground_up)
e <- 20; c_ <- 1.06; t_ <- 1.04; u <- 0.03
for (m in c(0, 25, 60, 100, Inf)) {
  q <- deductible_quote(limited, e_ground, m, e, loss_conversion = c_, tax_multiplier = t_,
                        uncollectible = u, unlimited_expected = e_ground)
  reimbursement <- mean(pmin(limited, m))
  stopifnot(near(q$reimbursement, reimbursement, 1e-12, 1e-12))
  stopifnot(near(q$insurer_loss, e_ground - reimbursement, 1e-12, 1e-12))
  stopifnot(near(q$per_occurrence_excess, e_ground - mean(limited), 1e-12))
  stopifnot(near(q$aggregate_excess, mean(pmax(limited - m, 0)), 1e-12, 1e-12))
  stopifnot(near(q$uncollectible, u * c_ * reimbursement, 1e-12, 1e-12))
  stopifnot(near(q$premium, t_ * (e + e_ground - (1 - u) * c_ * reimbursement), 1e-12))
  cost <- q$guaranteed_cost - (t_ - 1) * c_ * reimbursement + t_ * u * c_ * reimbursement
  stopifnot(near(q$insured_cost, cost, 1e-12))
}

# The uncollectible share loads the premium by u times the bill.
base <- deductible_quote(years, big_e, 120, 30, loss_conversion = 1.1)
loaded <- deductible_quote(years, big_e, 120, 30, loss_conversion = 1.1, uncollectible = 0.1)
stopifnot(base$uncollectible == 0, near(loaded$uncollectible, 0.1 * base$billed, 1e-14))
stopifnot(near(loaded$premium, base$premium + 0.1 * base$billed, 1e-13))

# The plan is the retro plan with minimum P and maximum P + c M (T = 1).
q <- deductible_quote(years, big_e, 120, 30, loss_conversion = 1.1)
b <- retro_balance(years, big_e, 30, 1.1, 1, minimum = q$premium, maximum = q$premium + 1.1 * 120)
stopifnot(near_abs(b$basic, q$premium, 1e-9), abs(b$entry_ratio_minimum) < 1e-12)
stopifnot(near_abs(mean(retro_premium(years, basic = q$premium, lcm = 1.1, minimum = q$premium,
                                      maximum = q$premium + 1.1 * 120)), q$insured_cost, 1e-9))
stopifnot(near_abs(q$insured_cost, q$guaranteed_cost, 1e-9))

# A limited Table M is refused, and so is a table on another mean.
lim <- pmin(years, 150)
expect_error_like(deductible_quote(lim, big_e, 60, 15), "Table L")
stopifnot(deductible_quote(lim, big_e, 60, 15, unlimited_expected = big_e)$premium > 0)
expect_error_like(deductible_quote(c(1, 3), big_e, 50, 10), "expected loss")

# Bad plans, a negative premium and an overflow are refused.
expect_error_like(deductible_quote(years, 0, 10, 0), "expected_loss")
expect_error_like(deductible_quote(years, big_e, -1, 0), "aggregate_limit")
expect_error_like(deductible_quote(years, big_e, NaN, 0), "aggregate_limit")
expect_error_like(deductible_quote(years, big_e, 10, -1), "expense")
expect_error_like(deductible_quote(years, big_e, 10, 0, loss_conversion = 0), "loss_conversion")
expect_error_like(deductible_quote(years, big_e, 10, 0, tax_multiplier = Inf), "tax_multiplier")
for (bad in c(-0.1, 1.5, NaN)) {
  expect_error_like(deductible_quote(years, big_e, Inf, 0, uncollectible = bad), "between 0 and 1")
}
expect_error_like(deductible_quote(years, big_e, Inf, 10, loss_conversion = 5), "negative")
for (u in c(0, 1)) {
  expect_error_like(deductible_quote(2, 2, Inf, 0, loss_conversion = .Machine$double.xmax,
                                     uncollectible = u), "not finite")
}

# A loss far above the limit keeps the whole limit (2^54).
big <- 2^54
q <- deductible_quote(big, big, 1, 0)
stopifnot(q$reimbursement == 1, q$billed == 1)

# Dividends: a sample against the direct expectation of D(L).
for (cfg in list(c(0.7, 0, Inf), c(0.5, 0.03, 15), c(1, 0.1, 40))) {
  s <- cfg[1]; f <- cfg[2]; mx <- cfg[3]
  for (threshold in c(0, 30, 75, 110, 400)) {
    r <- dividend_evaluate(years, 120, s, threshold, flat = f, maximum = mx)
    direct <- mean(dividend_paid(120, s, threshold, years, flat = f, maximum = mx))
    stopifnot(identical(names(r), c("threshold", "entry_ratio", "entry_ratio_cap",
                                    "expected_dividend", "net_premium", "dividend_ratio")))
    stopifnot(near(r$expected_dividend, direct, 1e-12, 1e-12), near(r$net_premium, 120 - direct, 1e-12))
    stopifnot(near(r$dividend_ratio, direct / 120, 1e-12), r$threshold == threshold)
    stopifnot(near(r$entry_ratio, threshold / big_e, 1e-15, 1e-15))
    stopifnot(near(r$entry_ratio_cap, max(threshold - mx / s, 0) / big_e, 1e-15, 1e-15))
  }
}

# On losses held to a limit, a Table L gives the same.
r <- dividend_evaluate(lim, 120, 0.6, 60, maximum = 25, unlimited_expected = big_e)
stopifnot(near(r$expected_dividend, mean(dividend_paid(120, 0.6, 60, lim, maximum = 25)), 1e-12))

# The doctest numbers: half the shortfall below 70 of a loss of 60.
r <- dividend_evaluate(60, 100, 0.5, 70)
stopifnot(r$expected_dividend == 5)
stopifnot(near_abs(dividend_balance(60, 100, 0.5, 95)$threshold, 70, 1e-9))
stopifnot(dividend_paid(100, 0.5, 70, c(60, 80)) == c(5, 0))

# Balancing recovers the net premium, and evaluating there agrees.
for (cfg in list(c(0.5, 0, Inf, 130), c(0.8, 0.02, 30, 135), c(1, 0.05, 60, 100))) {
  r <- dividend_balance(years, 150, cfg[1], cfg[4], flat = cfg[2], maximum = cfg[3])
  stopifnot(near(r$net_premium, cfg[4], 1e-12))
  again <- dividend_evaluate(years, 150, cfg[1], r$threshold, flat = cfg[2], maximum = cfg[3])
  stopifnot(near(again$net_premium, cfg[4], 1e-12))
}
r <- dividend_balance(years, 150, 0.5, 144, flat = 0.04, maximum = 30)
stopifnot(r$threshold == 0, near(r$net_premium, 144, 1e-14))

# A plan with no sliding dividend balances at its flat dividend.
r <- dividend_balance(years, 100, 0.5, 90, flat = 0.1, maximum = 0)
stopifnot(r$threshold == 0, r$expected_dividend == 10)
expect_error_like(dividend_balance(years, 100, 0.5, 89, flat = 0.1, maximum = 0), "no threshold balances")

# A capped dividend that is attained balances (the bounded-loss cap equality).
r <- dividend_evaluate(10, 100, 1, 15, maximum = 5)
stopifnot(r$net_premium == 95, near(r$entry_ratio_cap, 1, 1e-15))
b <- dividend_balance(10, 100, 1, 95, maximum = 5)
stopifnot(near(b$threshold, 15, 1e-9), near(b$net_premium, 95, 1e-12))
expect_error_like(dividend_balance(10, 100, 1, 94.9, maximum = 5), "no threshold balances")

# A tiny share balances at a huge threshold; a threshold far above the cap
# pays the whole cap (2^54).
b <- dividend_balance(1, 10, 1e-13, 9)
stopifnot(near(b$threshold, 1 + 1e13, 1e-9), near(b$net_premium, 9, 1e-9))
stopifnot(dividend_evaluate(1, 10, 1, 2^54, maximum = 1)$expected_dividend == 1)

# Bad dividend plans, targets and thresholds are refused.
expect_error_like(dividend_evaluate(years, 0, 0.5, 10), "premium")
expect_error_like(dividend_evaluate(years, -1, 0.5, 10), "premium")
expect_error_like(dividend_evaluate(years, NaN, 0.5, 10), "premium")
expect_error_like(dividend_evaluate(years, 100, 0, 10), "share")
expect_error_like(dividend_evaluate(years, 100, 1.5, 10), "share")
expect_error_like(dividend_evaluate(years, 100, 0.5, 10, flat = 1), "flat")
expect_error_like(dividend_evaluate(years, 100, 0.5, 10, maximum = -1), "maximum")
for (net in c(145, 113.9)) {
  expect_error_like(dividend_balance(years, 150, 0.5, net, flat = 0.04, maximum = 30), "no threshold balances")
}
for (net in c(NaN, Inf)) {
  expect_error_like(dividend_balance(years, 150, 0.5, net, flat = 0.04, maximum = 30), "net_premium")
}
for (th in c(-1, NaN, Inf)) {
  expect_error_like(dividend_evaluate(years, 150, 0.5, th, flat = 0.04, maximum = 30), "threshold")
}

# A target written at a bound balances: 100 (1 - 0.07) is 93, an ulp above
# 100 - 0.07 * 100, and 100 - 98.8 a few ulps above 0.01 * 100 + 0.2.
stopifnot(dividend_balance(1, 100, 0.5, 93, flat = 0.07)$threshold == 0)
expect_error_like(dividend_balance(1, 100, 0.5, 93.000001, flat = 0.07), "no threshold balances")
stopifnot(near_abs(dividend_balance(10, 100, 1, 98.8, flat = 0.01, maximum = 0.2)$threshold, 10.2, 1e-9))

# A missing or infinite loss or threshold is refused, not paid the flat dividend.
stopifnot(dividend_paid(100, 0.5, 60, 40, flat = 0.1) == 20)
for (bad in c(NA_real_, NaN, Inf, -Inf)) {
  expect_error_like(dividend_paid(100, 0.5, 60, c(40, bad), flat = 0.1), "loss must be finite")
  expect_error_like(dividend_paid(100, 0.5, bad, 40, flat = 0.1), "threshold must be finite")
}
expect_error_like(dividend_paid(100, 0.5, 60, NA, flat = 0.1), "loss must be finite")
cat("ok\n")
