source("R/prospicio/tests/helper.R")
library(prospicio)

# The likelihood families, dispersion sub-model, predictive coverage and
# profile intervals of logistic credibility (Morris 2026, #1235).
accounts <- rep(c("A", "B", "C", "D", "E", "F", "G", "H"), each = 5)
periods <- rep(2000:2004, times = 8)
exposure <- c(
  100, 110, 120, 130, 140,
  300, 310, 320, 330, 340,
  900, 950, 1000, 1050, 1100,
  150, 160, 170, 180, 190,
  600, 620, 640, 660, 680,
  2000, 2100, 2200, 2300, 2400,
  50, 55, 60, 65, 70,
  4000, 4100, 4200, 4300, 4400
)
ratios <- c(
  0.9, 0.8, 1.0, 0.95, 0.85,
  0.6, 0.7, 0.0, 0.7, 0.66,
  0.75, 0.72, 0.78, 0.74, 0.77,
  1.1, 1.2, 1.0, 1.15, 1.05,
  0.5, 0.55, 0.6, 0.52, 0.58,
  0.7, 0.71, 0.69, 0.7, 0.72,
  1.4, 0.0, 1.1, 0.9, 1.3,
  0.65, 0.66, 0.64, 0.67, 0.65
)
counts <- round(exposure * ratios / 10)
is_train <- periods > 2000
train <- which(is_train)
ratio_panel <- experience_panel(accounts, periods, exposure, ratios,
                                is_train = is_train, max_lags = 3, exposure_bands = 2)
count_panel <- experience_panel(accounts, periods, exposure, counts,
                                is_train = is_train, max_lags = 3, exposure_bands = 2,
                                input = "count")

# Count likelihoods against base R's densities, every row at weight 1
# (weight_exponent is ignored).
for (family in c("poisson", "negative_binomial")) {
  p <- if (family == "poisson") 5 else 6
  params <- -1.2 + 0.25 * (seq_len(p) - 1)
  ev <- logistic_credibility_evaluate(count_panel, params, family = family)
  m <- exposure[train] * ev$components$rate[train]
  want <- if (family == "poisson") {
    sum(dpois(counts[train], m, log = TRUE))
  } else {
    k <- exp(params[match("log_shape", ev$names)])
    sum(dnbinom(counts[train], size = k, mu = m, log = TRUE))
  }
  near(ev$log_likelihood, want, rel = 1e-10)
}
stopifnot(!("log_shape" %in% logistic_credibility_evaluate(
  count_panel, -1.2 + 0.25 * 0:4, family = "poisson")$names))

# The gamma with dispersion by exposure: the row's shape on the raw log
# exposure, centred at its training mean.
positive <- ifelse(ratios > 0, ratios, 0.5)
pos_panel <- experience_panel(accounts, periods, exposure, positive,
                              is_train = is_train, max_lags = 3, exposure_bands = 2)
params <- -1.2 + 0.25 * 0:6
ev <- logistic_credibility_evaluate(pos_panel, params, weight_exponent = 0,
                                    dispersion = "by_exposure")
stopifnot(identical(ev$names[5:6], c("log_shape", "log_shape.log_exposure")))
centre <- mean(log(exposure[train]))
a <- exp(params[5] + params[6] * (log(exposure[train]) - centre))
want <- sum(dgamma(positive[train], shape = a, rate = a / ev$components$rate[train], log = TRUE))
near(ev$log_likelihood, want, rel = 1e-10)

# The Tweedie takes the zero responses that the gamma refuses.
expect_error_like(logistic_credibility(ratio_panel, n_starts = 2), "positive response")
tw <- logistic_credibility(ratio_panel, family = "tweedie", power = 1.5, n_starts = 2)
stopifnot(tw$converged, tw$family == "tweedie", tw$power == 1.5)

# Predictive intervals, quantiles and coverage of the negative binomial.
nb <- logistic_credibility(count_panel, family = "negative_binomial", n_starts = 2)
pr <- logistic_credibility_predictive(nb, count_panel, level = 0.9)
stopifnot(attr(pr, "target") == "count")
k <- pr$shape
near(pr$upper, qnbinom(0.95, size = k, mu = pr$mean), rel = 0, abs = 0)
near(pr$lower, qnbinom(0.05, size = k, mu = pr$mean), rel = 0, abs = 0)
q <- logistic_credibility_quantiles(nb, count_panel, c(0.05, 0.5, 0.95))
stopifnot(identical(dim(q), c(length(periods), 3L)))
near(q[, 1], pr$lower, rel = 0)
held_out <- !is_train
cov <- logistic_credibility_coverage(nb, count_panel, rows = held_out, level = 0.9)
hits <- sum(pr$lower[held_out] <= pr$observed[held_out] & pr$observed[held_out] <= pr$upper[held_out])
stopifnot(cov$n == sum(held_out), cov$covered == hits, sum(cov$bands$n) == cov$n)
stopifnot(nb$dispersion_coefficients[["phi1"]] == 0)

# The gamma interval is the gamma quantile at the row's shape and rate.
g <- logistic_credibility(pos_panel, n_starts = 2)
pg <- logistic_credibility_predictive(g, pos_panel)
shape <- exp(g$coefficients[["log_shape"]])
near(pg$lower, qgamma(0.025, shape = shape, rate = shape / g$components$rate), rel = 1e-9)

# The profile interval: where the profile log-likelihood is chi-square(1)/2
# below the maximum, checked by a restricted fit.
pois <- logistic_credibility(count_panel, family = "poisson", decay_features = NULL)
iv <- logistic_credibility_profile(pois, count_panel, "z.intercept")
stopifnot(iv$lower <= iv$estimate, iv$estimate <= iv$upper, !iv$weighted)
for (end in c("lower", "upper")) {
  if (iv[[paste0(end, "_open")]]) next
  restricted <- logistic_credibility(count_panel, family = "poisson", decay_features = NULL,
                                     fixed = c(z.intercept = iv[[end]]))
  near(pois$log_likelihood - restricted$log_likelihood, qchisq(0.95, 1) / 2, rel = 0, abs = 1e-4)
}
map <- logistic_credibility(count_panel, family = "poisson", priors = "listing_4")
expect_error_like(logistic_credibility_profile(map, count_panel, "z.intercept"), "priors")

# Invalid specifications.
expect_error_like(logistic_credibility(ratio_panel, family = "tweedie"), "power")
expect_error_like(logistic_credibility(count_panel, power = 1.5), "power applies only")
expect_error_like(
  logistic_credibility(count_panel, family = "poisson", dispersion = "by_exposure"),
  "no dispersion"
)
expect_error_like(logistic_credibility(ratio_panel, family = "poisson"), "Count")
expect_error_like(logistic_credibility(ratio_panel, family = "tweedie", power = 2), "1 < p < 2")

# Commercial Auto (runtime extract, when built): the unweighted dispersion
# model against the independent scipy port.
extract <- file.path("target", "logistic_credibility", "comauto_98_07_ult.csv")
if (file.exists(extract)) {
  d <- utils::read.csv(extract)
  ca <- experience_panel(as.character(d$company_code), d$accident_year, d$earned_prem_net,
                         d$incurred_loss, is_train = d$accident_year %in% 2001:2005,
                         input = "amount", calendar_normalization = "retrospective")
  ref <- utils::read.csv(file.path("validation", "reference",
                                   "logistic_credibility_dispersion_comauto.csv"),
                         comment.char = "#")
  case <- ref[ref$case == "scalar_exposure_w0", ]
  par <- case$expected[case$quantity == "par"]
  fit <- logistic_credibility(ca, weight_exponent = 0, dispersion = "by_exposure")
  stopifnot(fit$log_likelihood >= -case$expected[case$quantity == "nll"] - 1e-6)
  near(unname(fit$coefficients), par, rel = 0, abs = 5e-3)
  cv <- logistic_credibility_coverage(fit, ca, rows = d$accident_year >= 2006)
  stopifnot(cv$n == 192,
            abs(cv$covered - case$expected[case$quantity == "covered" & case$arg == "all"]) <= 1)
}
