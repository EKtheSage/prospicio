library(prospicio)
source(file.path(local({ f <- grep("^--file=", commandArgs(FALSE), value = TRUE); if (length(f)) dirname(sub("^--file=", "", f[1])) else file.path("R", "prospicio", "tests") }), "helper.R"))

# The scenario generator and the projection from R (esg-dfa.md, PR 5), as
# python/tests/test_aggregate_esg.py: the matrices' shapes and their first
# column, a seed's paths replayed, the Rust doctests' numbers, ruin and
# breach, the losses' dependence, and the errors for names outside the
# vocabularies.

economy <- function(step = "quarterly") {
  esg(vasicek(0.3, 0.04, 0.01, 0.02),
      inflation = esg_inflation(0.5, 0.025, 0.02, 0.03),
      superimposed = superimposed_inflation(0.01, 0.5, 0.005),
      correlation = rbind(c(1, 0.4, 0), c(0.4, 1, 0.3), c(0, 0.3, 1)),
      step = step, maturities = c(1, 5))
}

# The scenarios come back as matrices by path and step.
sc <- esg_simulate(economy(), 3, 50, seed = 4)
stopifnot(sc@n_sims == 50, sc@n_steps == 12, sc@step == "quarterly")
stopifnot(identical(sc@times[1:2], c(0, 0.25)), identical(sc@maturities, c(1, 5)))
for (m in list(short_rates(sc), deflators(sc), inflation_rates(sc), index_levels(sc, "price"),
               index_levels(sc), bond_prices(sc, 2))) {
  stopifnot(identical(dim(m), c(50L, 13L)))
}
stopifnot(all(short_rates(sc)[, 1] == 0.02), all(deflators(sc)[, 1] == 1),
          all(index_levels(sc)[, 1] == 1))
stopifnot(identical(dim(superimposed_excess(sc)), c(50L, 3L)))
curve <- scenario_curve(sc, 1, 0)
stopifnot(identical(curve$maturities, c(1, 5)), length(curve$rates) == 2)
# Bond prices at step 0 are the same on every path, and the first path's
# second maturity is the curve's second rate, annually compounded.
stopifnot(near(bond_prices(sc, 2)[1, 1], (1 + curve$rates[2])^-5, rel = 1e-12))
again <- esg_simulate(economy(), 3, 50, seed = 4)
stopifnot(identical(short_rates(sc), short_rates(again)))
# A path is the same whatever the number of paths.
fewer <- esg_simulate(economy(), 3, 10, seed = 4)
stopifnot(identical(short_rates(fewer), short_rates(sc)[1:10, ]))

# The models report their moments.
v <- vasicek(0.3, 0.04, 0.01, 0.02)
stopifnot(v@a == 0.3, v@b == 0.04, v@sigma == 0.01, v@r0 == 0.02)
stopifnot(near(mean(v, 2), 0.04 + (0.02 - 0.04) * exp(-0.6)))
stopifnot(near(variance(v, 2), 0.01^2 / 0.6 * (1 - exp(-1.2))))
stopifnot(near(mean(v, 1), 0.025184, abs = 5e-7))
p <- bond_price(v, 0.02, c(1, 5))
stopifnot(length(p) == 2, all(p > 0 & p < 1))
cr <- cir(0.4, 0.03, 0.08, 0.02)
stopifnot(feller(cr), near(mean(cr, 0), 0.02), bond_price(cr, 0.02, 5) < 1)
s <- svensson(c(0.04, -0.02, 0.01, 0), c(2, 8))
stopifnot(identical(s@beta, c(0.04, -0.02, 0.01, 0)), identical(s@tau, c(2, 8)))
stopifnot(near(spot_rate(s, 30), 0.0393, abs = 5e-5))
stopifnot(near(discount_factor(s, 10), exp(-10 * spot_rate(s, 10))))
m <- c(1, 2, 5, 10, 20, 30)
stopifnot(near(spot_rate(svensson_fit(m, spot_rate(s, m)), 7), spot_rate(s, 7), rel = 0, abs = 1e-5))
hw <- hull_white(0.1, 0.01, svensson = s)
stopifnot(hw@a == 0.1, near(discount_factor(hw, 4), discount_factor(s, 4)))
hw <- hull_white(0.1, 0.01, maturities = c(1, 10), rates = c(0.03, 0.04))
stopifnot(near(discount_factor(hw, 1), 0.970874, abs = 5e-7), is.finite(forward_rate(hw, 2)))
i <- esg_inflation(0.5, 0.025, 0.01, 0.03)
stopifnot(i@kappa == 0.5, i@mean == 0.025)
stopifnot(near(variance(i, 50), stationary_variance(i)), inflation_index_mean(i, 1) > 1)
stopifnot(near(inflation_log_index_mean(i, 0), 0, abs = 1e-15), inflation_log_index_variance(i, 1) > 0)
stopifnot(near(variance(superimposed_inflation(0, 0.5, 0.1), 1), 0.01))
stopifnot(near(stationary_variance(superimposed_inflation(0.01, 0.5, 0.01)), 0.00013333, abs = 5e-9))
cyc <- underwriting_cycle(0, 1.2, -0.6, 0.05, 0)
stopifnot(near(cyc@period, 9.176, abs = 1e-3), is.na(underwriting_cycle(0, 0.5, 0, 0.05, 0)@period))
stopifnot(near(mean(cyc, 3), 0, abs = 1e-15), near(variance(cyc, 1), 0.05^2))

# The projection matches the Rust doctest.
pr <- dfa_projection(rbind(c(60, 70, 80), c(50, 120, 40)), 200,
                     premiums = rep(100, 3), expense_ratio = 0.3, payout = c(0.5, 0.5))
paths <- run_projection(pr)
stopifnot(paths@n_sims == 2, paths@years == 3, paths@opening_surplus == 200)
stopifnot(near(projection_values(paths, "result")[2, ], c(20, -50, 30), abs = 1e-9))
stopifnot(near(projection_values(paths, "surplus")[2, 3], 200, abs = 1e-9))
stopifnot(identical(ruin_probability(paths, 3), list(probability = 0, standard_error = 0)))
stopifnot("surplus_before_capital" %in% projection_lines())
for (b in list(capital_breach(paths, 3, 150), capital_breach(paths, 3, c(150, 150, 150)),
               capital_breach(paths, 3, 1.5, basis = "premium"))) {
  stopifnot(identical(names(b), c("probability", "standard_error", "shortfall")))
}
stopifnot(is.na(capital_breach(paths, 3, 0)$shortfall))

# The rules and the economy run together.
years <- 4
n <- 2000
sc <- esg_simulate(economy(), years, n, seed = 7)
set.seed(3)
losses <- matrix(rgamma(n * years, shape = 4, scale = 20), n, years)
pr <- dfa_projection(losses, 300, premiums = rep(100, years), expense_ratio = 0.25,
                     opening_reserves = c(40, 20), payout = c(0.6, 0.4),
                     bonds = data.frame(share = 0.5, duration = 5),
                     cycle = underwriting_cycle(0, 1.2, -0.6, 0.05, 0), cycle_seed = 2,
                     tax_rate = 0.2, dividend_above = 2, inject_below = 0.5,
                     dependence = "gumbel", dependence_parameter = 2, dependence_seed = 5)
paths <- run_projection(pr, sc)
surplus <- projection_values(paths, "surplus")
moves <- projection_values(paths, "result") - projection_values(paths, "tax") -
  projection_values(paths, "dividends") + projection_values(paths, "injections")
before <- cbind(rep(paths@opening_surplus, n), surplus[, -years])
stopifnot(near(surplus - before, moves, rel = 1e-9, abs = 1e-9))
# The dependence keeps each year's losses as a set.
levels <- index_levels(sc)[, seq(5, 17, by = 4)]
base <- projection_values(paths, "incurred_losses") / levels
stopifnot(near(apply(base, 2, sort), apply(losses, 2, sort), rel = 1e-9))
r <- ruin_probability(paths, 4)
stopifnot(r$probability >= 0, r$probability <= 1, r$standard_error >= 0)

# Names outside the vocabularies are refused.
expect_error_like(esg(vasicek(0.3, 0.04, 0.01, 0.02), step = "weekly"),
                  'step must be "monthly", "quarterly" or "annual"')
expect_error_like(projection_values(run_projection(dfa_projection(matrix(1), 10)), "profit"),
                  "line must be")
expect_error_like(dfa_projection(matrix(1), 10, dependence = "vine"), "dependence must be")
expect_error_like(index_levels(sc, "wages"), "index must be")
expect_error_like(capital_breach(paths, 3, 1, basis = "assets"), "basis must be")
expect_error_like(hull_white(0.1, 0.01), "give the initial curve")
expect_error_like(esg(lognormal(0, 1)), "rate must be")
stopifnot(inherits(tryCatch(run_projection(dfa_projection(matrix(1), 10, dependence = "gaussian",
                                                          dependence_parameter = 0.5)),
                            error = identity), "error"))
cat("test-aggregate-esg.R: ok\n")
