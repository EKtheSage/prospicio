source("R/prospicio/tests/helper.R")
library(prospicio)

# The joint gamma fit of logistic credibility (Morris 2026, #1234).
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
  0.6, 0.7, 0.65, 0.7, 0.66,
  0.75, 0.72, 0.78, 0.74, 0.77,
  1.1, 1.2, 1.0, 1.15, 1.05,
  0.5, 0.55, 0.6, 0.52, 0.58,
  0.7, 0.71, 0.69, 0.7, 0.72,
  1.4, 0.6, 1.1, 0.9, 1.3,
  0.65, 0.66, 0.64, 0.67, 0.65
)
panel <- experience_panel(accounts, periods, exposure, ratios,
                          is_train = periods > 2000, max_lags = 3)
train <- which(panel$is_train)

# The weighted log-likelihood against the gamma density in base R.
params <- c(-0.2, 0.1, 0.3, 0.4, 2.5, 0.7)
ev <- logistic_credibility_evaluate(panel, params, weight_exponent = 0.5)
stopifnot(identical(ev$names, c(
  "complement.intercept", "complement.log_exposure", "z.intercept",
  "z.log_lookback_exposure", "log_shape", "decay.intercept"
)))
shape <- exp(params[5])
w <- exposure[train]^0.5
w <- w / mean(w)
rate <- ev$components$rate[train]
want <- sum(w * dgamma(ratios[train], shape = shape, rate = shape / rate, log = TRUE))
near(ev$log_likelihood, want, rel = 1e-12)
z <- plogis(params[3] + params[4] * panel$log_lookback_exposure_std[train])
near(ev$components$z[train], z, rel = 1e-13)

# Rolling Buhlmann-Straub is the model with b = sd and no decay.
s <- panel$standardization$log_lookback_exposure
k <- 900
bs <- logistic_credibility_evaluate(
  panel, c(log(0.8), s$mean - log(k), s$sd, 2),
  complement_features = "intercept", decay_features = NULL
)
e <- panel$lookback_exposure
has <- e > 0
near(bs$components$z[has], e[has] / (e[has] + k), rel = 0, abs = 1e-12)
stopifnot(all(bs$components$z[!has] == 0))
near(bs$components$implied_k[has], k, rel = 1e-9)

# Fits: maximum likelihood, the restricted B-S slope and their LR test.
full <- logistic_credibility(panel, n_starts = 3)
stopifnot(inherits(full, "logistic_credibility_fit"), full$converged)
stopifnot(full$n_obs == 32, full$n_accounts == 8, full$n_estimated == 6)
stopifnot(identical(full$starts$kind, c("nested_bs", "companion", "uniform")))
near(full$log_posterior, max(full$starts$objective), rel = 1e-12)
stopifnot(identical(is.nan(full$standard_errors), full$at_bound | full$fixed))
stopifnot(identical(dim(full$covariance), c(6L, 6L)))
stopifnot(nrow(full$components) == panel$n_rows)

# A genuine nested restriction: the B-S slope on the same rows.
restricted <- logistic_credibility(panel, n_starts = 3, fixed = c(z.log_lookback_exposure = s$sd))
lr <- logistic_credibility_lrt(full, restricted)
stopifnot(lr$df == 1, isTRUE(lr$weighted), is.logical(lr$boundary))
near(lr$statistic, max(0, 2 * (full$log_likelihood - restricted$log_likelihood)), rel = 1e-12, abs = 1e-12)

# What the test cannot establish is refused.
expect_error_like(
  logistic_credibility_lrt(full, logistic_credibility(panel, weight_exponent = 0, decay_features = NULL)),
  "case weights"
)
other <- experience_panel(accounts, periods, exposure, ifelse(accounts == "H", 1.5, 1) * ratios,
                          is_train = periods > 2000, max_lags = 3)
expect_error_like(
  logistic_credibility_lrt(full, logistic_credibility(other, fixed = c(z.log_lookback_exposure = s$sd))),
  "different responses"
)
expect_error_like(
  logistic_credibility_lrt(full, logistic_credibility(panel, priors = "listing_4",
                                                      fixed = c(z.log_lookback_exposure = s$sd))),
  "priors"
)
stopped <- logistic_credibility(panel, max_iterations = 0, fixed = c(z.log_lookback_exposure = s$sd))
stopifnot(!stopped$converged)
expect_error_like(logistic_credibility_lrt(full, stopped), "did not converge")
expect_error_like(
  logistic_credibility_lrt(full, logistic_credibility(panel, decay_features = NULL)),
  "cannot reach"
)
open_bounds <- list(decay_level = c(-6, Inf))
lr_open <- logistic_credibility_lrt(
  logistic_credibility(panel, n_starts = 3, bounds = open_bounds),
  logistic_credibility(panel, bounds = open_bounds, decay_features = NULL)
)
stopifnot(lr_open$df == 1, isTRUE(lr_open$boundary))

# The whole restricted family must lie in the full one.
sub <- logistic_credibility(panel, n_starts = 3,
                            fixed = c(z.log_lookback_exposure = s$sd, decay.intercept = 0))
crossed <- logistic_credibility(panel, n_starts = 3,
                                fixed = c(complement.intercept = sub$coefficients[["complement.intercept"]]))
expect_error_like(logistic_credibility_lrt(crossed, sub), "complement level for band Small")
v <- restricted$coefficients[["complement.intercept"]]
narrow <- logistic_credibility(panel, n_starts = 3, bounds = list(complement_intercept = c(v - 0.2, v + 0.2)))
expect_error_like(logistic_credibility_lrt(narrow, restricted), "complement level for band Small")
lags <- c("intercept", "log_lookback_exposure", "lag_count")
inert <- logistic_credibility(panel, n_starts = 3, z_features = lags,
                              fixed = c(z.lag_count = 0, z.log_lookback_exposure = s$sd))
lr_inert <- logistic_credibility_lrt(full, inert)
stopifnot(lr_inert$df == 1)
near(lr_inert$statistic, lr$statistic, rel = 1e-6, abs = 1e-6)
active <- logistic_credibility(panel, n_starts = 3, z_features = lags,
                               fixed = c(z.lag_count = 0.25, z.log_lookback_exposure = s$sd))
expect_error_like(logistic_credibility_lrt(full, active), "no counterpart")

# What defines the likelihoods is compared: an unused band partition is not.
mk <- function(e = exposure, y = ratios, b = 3L) {
  experience_panel(accounts, periods, e, y, is_train = periods > 2000, max_lags = 3, exposure_bands = b)
}
lr_bands <- logistic_credibility_lrt(
  full, logistic_credibility(mk(b = 2L), n_starts = 3, fixed = c(z.log_lookback_exposure = s$sd))
)
near(lr_bands$statistic, lr$statistic, rel = 1e-6, abs = 1e-6)
# Fixed constraints first: a band of another partition fixed at 0 is not
# read, and a reference band fixed at 0 does not alias.
two <- mk(b = 2L)
band <- paste0("band:", two$standardization$exposure_band_names[1])
banded <- function(value = NULL) {
  fixed <- c(z.log_lookback_exposure = s$sd)
  if (!is.null(value)) fixed[[paste0("z.", band)]] <- value
  logistic_credibility(two, n_starts = 3, z_features = c("intercept", "log_lookback_exposure", band),
                       fixed = fixed)
}
lr_zero <- logistic_credibility_lrt(full, banded(0))
stopifnot(lr_zero$df == 1)
near(lr_zero$statistic, lr$statistic, rel = 1e-6, abs = 1e-6)
expect_error_like(logistic_credibility_lrt(full, banded(0.1)), "standardised features")
expect_error_like(logistic_credibility_lrt(full, banded()), "standardised features")
three <- c("intercept", "band:Small", "band:Mid", "band:Large")
lr_two <- logistic_credibility_lrt(
  logistic_credibility(panel, n_starts = 3, decay_features = c("intercept", "band:Mid", "band:Large")), full
)
lr_ref <- logistic_credibility_lrt(
  logistic_credibility(panel, n_starts = 3, decay_features = three, fixed = c(`decay.band:Small` = 0)), full
)
stopifnot(lr_two$df == 2, lr_ref$df == 2)
near(lr_two$statistic, 0.0029284, rel = 0, abs = 1e-6)
near(lr_ref$statistic, lr_two$statistic, rel = 1e-6, abs = 1e-6)
expect_error_like(
  logistic_credibility_lrt(logistic_credibility(panel, n_starts = 3, decay_features = three,
                                                fixed = c(`decay.band:Small` = 0.5)), full),
  "decay level for band Small"
)
# Levels, not one parametrisation: the intercept fixed at 0 with three free
# bands nests a scalar decay in [-4, 4], as the pure band design in [-5, 5].
scalar <- logistic_credibility(panel, n_starts = 3, bounds = list(decay_level = c(-4, 4)))
pinned <- logistic_credibility(panel, n_starts = 3, decay_features = three,
                               fixed = c(decay.intercept = 0))
lr_pinned <- logistic_credibility_lrt(pinned, scalar)
stopifnot(lr_pinned$df == 2)
near(lr_pinned$statistic, 0.012574922160, rel = 0, abs = 1e-8)
pure <- logistic_credibility(panel, n_starts = 3, decay_features = "bands",
                             bounds = list(decay_level = c(-5, 5)))
near(logistic_credibility_lrt(pure, scalar)$statistic, lr_pinned$statistic, rel = 1e-6, abs = 1e-6)
expect_error_like(logistic_credibility_lrt(pinned, full), "outside the full model's [-5, 5]")
expect_error_like(
  logistic_credibility_lrt(logistic_credibility(panel, n_starts = 3, decay_features = three), full),
  "full fit is aliased"
)
# Identification on the rows each part acts on, and boundaries only at real
# edges of the full family.
rfit <- function(q, ...) logistic_credibility(q, n_starts = 3, weight_exponent = 0,
  bounds = list(log_shape = c(-5, 12)), decay_features = NULL, ...)
trained <- function(mask, b = 3L) {
  experience_panel(accounts, periods, exposure, ratios, is_train = mask, max_lags = 3, exposure_bands = b)
}
q <- trained(ifelse(accounts %in% c("A", "D", "G"), periods == 2000, periods > 2000))
null <- rfit(q, z_features = "intercept", fixed = c(z.intercept = 0))
lr_plain <- logistic_credibility_lrt(rfit(q, z_features = "intercept"), null)
stopifnot(lr_plain$df == 1)
near(lr_plain$statistic, 21.4034033028, rel = 0, abs = 1e-7)
near(lr_plain$p_value, 3.72110088851e-6, rel = 0, abs = 1e-12)
expect_error_like(logistic_credibility_lrt(rfit(q, z_features = c("intercept", "band:Small")), null),
                  "z.band:Small is free but no estimation row")
stopifnot(logistic_credibility_lrt(rfit(q, z_features = c("intercept", "band:Mid")), null)$df == 2)
for (b in c(1L, 3L)) {
  q <- trained(periods > 2000, b)
  a <- rfit(q, complement_features = "intercept", z_features = "intercept")
  t <- logistic_credibility_lrt(a, rfit(q, complement_features = "intercept", z_features = "intercept",
                                       fixed = c(z.intercept = 0)))
  near(t$statistic, 4.2809462710427, rel = 0, abs = 1e-7)
  near(t$p_value, 0.0385418854658, rel = 0, abs = 1e-10)
  stopifnot(t$df == 1, isFALSE(t$boundary))
  edge <- rfit(q, complement_features = "intercept", z_features = "intercept", fixed = c(z.intercept = -6))
  stopifnot(isTRUE(logistic_credibility_lrt(a, edge)$boundary))
}
# Inert only over the whole family: a fixed complement equal to the one lag's
# rate on the Small rows, and a fixed decay with one lag.
one <- experience_panel(accounts, periods, exposure, ratios, is_train = periods > 2000, max_lags = 1)
ofit <- function(..., z_features = "intercept", decay_features = NULL) {
  logistic_credibility(one, n_starts = 3, weight_exponent = 0,
    bounds = list(log_shape = c(-5, 12), decay_level = c(-6, Inf)),
    complement_features = "intercept", z_features = z_features, decay_features = decay_features, ...)
}
small_rows <- which(one$exposure_band_labels == "Small" & periods > 2000)
matched <- rep(0.75, 40)
matched[small_rows] <- ratios[small_rows - 1]
mfit <- function(comp, ...) ofit(complement = "fixed", fixed_complement = comp, ...)
lr_m <- logistic_credibility_lrt(mfit(matched), mfit(matched, fixed = c(z.intercept = 0)))
stopifnot(lr_m$df == 1)
near(lr_m$statistic, 1.47906503698, rel = 0, abs = 1e-8)
near(lr_m$p_value, 0.2239208632, rel = 0, abs = 1e-9)
for (blend in c("arithmetic", "geometric")) {
  expect_error_like(logistic_credibility_lrt(
    mfit(matched, blend = blend, z_features = c("intercept", "band:Small")),
    mfit(matched, blend = blend, fixed = c(z.intercept = 0))
  ), "z.band:Small is free")
}
shifted <- matched
shifted[one$exposure_band_labels == "Small"] <- 1.25 * shifted[one$exposure_band_labels == "Small"]
stopifnot(logistic_credibility_lrt(mfit(shifted, z_features = c("intercept", "band:Small")),
                                   mfit(shifted, fixed = c(z.intercept = 0)))$df == 2)
dfix <- function(...) ofit(decay_features = "intercept", ...)
for (pair in list(
  list(dfix(fixed = c(decay.intercept = 0)), ofit(fixed = c(z.intercept = 0))),
  list(ofit(), dfix(fixed = c(decay.intercept = 0, z.intercept = 0)))
)) {
  t <- logistic_credibility_lrt(pair[[1]], pair[[2]])
  stopifnot(t$df == 1, isFALSE(t$boundary))
  near(t$statistic, 0.523700181487, rel = 0, abs = 1e-8)
  near(t$p_value, 0.4692675437, rel = 0, abs = 1e-9)
}
expect_error_like(logistic_credibility_lrt(dfix(), ofit()), "decay.intercept is free")
# Row by row: a free complement.band:Mid with the intercept fixed at 0 leaves
# the complement of every Small row at exp(0) = 1, their one lag's rate, so a
# free z.band:Small is refused; a free complement.band:Small makes it act.
y_one <- ratios
y_one[small_rows - 1] <- 1
row_panel <- experience_panel(accounts, periods, exposure, y_one, is_train = periods > 2000, max_lags = 1)
rowfit <- function(band, z = "intercept", fix = NULL) {
  logistic_credibility(row_panel, n_starts = 3, weight_exponent = 0,
    bounds = list(log_shape = c(-5, 12), decay_level = c(-6, Inf)),
    complement_features = c("intercept", paste0("band:", band)), z_features = z, decay_features = NULL,
    fixed = c(complement.intercept = 0, fix))
}
row_full <- rowfit("Mid")
row_null <- rowfit("Mid", fix = c(z.intercept = 0))
t <- logistic_credibility_lrt(row_full, row_null)
stopifnot(t$df == 1, isTRUE(t$boundary))
near(t$statistic, 35.4521031195, rel = 0, abs = 1e-6)
near(t$p_value, 2.6139998786772e-9, rel = 1e-6, abs = 0)
row_extra <- rowfit("Mid", z = c("intercept", "band:Small"))
stopifnot(all(row_extra$components$complement[small_rows] == 1),
          all(row_extra$components$experience[small_rows] == 1))
expect_error_like(logistic_credibility_lrt(row_extra, row_null), "full fit is aliased (z.band:Small is free")
expect_error_like(logistic_credibility_lrt(row_extra, row_full), "full fit is aliased (z.band:Small is free")
expect_error_like(logistic_credibility_lrt(row_full, row_extra), "restricted fit is aliased (z.band:Small is free")
row_null <- rowfit("Small", fix = c(z.intercept = 0))
t <- logistic_credibility_lrt(rowfit("Small"), row_null)
stopifnot(t$df == 1)
near(t$statistic, 55.356422090650, rel = 0, abs = 1e-6)
stopifnot(logistic_credibility_lrt(rowfit("Small", z = c("intercept", "band:Small")), row_null)$df == 2)
# A decay with a fixed intercept and a free Mid column is one lambda on the
# Small rows: with the complement fixed at their decayed rate, a free
# z.band:Small is refused; a free decay intercept makes it act.
later <- experience_panel(accounts, periods, exposure, ratios, is_train = periods > 2001, max_lags = 3)
later_small <- which(later$exposure_band_labels == "Small" & periods > 2001)
dfit <- function(..., z = "intercept", decay = "intercept", comp = NULL) {
  args <- list(later, n_starts = 3, weight_exponent = 0,
    bounds = list(log_shape = c(-5, 12), decay_level = c(-6, Inf)),
    z_features = z, decay_features = decay, ...)
  if (is.null(comp)) args$complement_features <- "intercept"
  else args <- c(args, list(complement = "fixed", fixed_complement = comp))
  do.call(logistic_credibility, args)
}
rate <- dfit(fixed = c(decay.intercept = 0.5))$components$experience
matched3 <- rep(0.75, 40)
matched3[later_small] <- rate[later_small]
mid_decay <- c("intercept", "band:Mid")
null3 <- dfit(decay = mid_decay, comp = matched3, fixed = c(decay.intercept = 0.5, z.intercept = 0))
stopifnot(logistic_credibility_lrt(
  dfit(decay = mid_decay, comp = matched3, fixed = c(decay.intercept = 0.5)), null3)$df == 1)
expect_error_like(logistic_credibility_lrt(
  dfit(decay = mid_decay, comp = matched3, z = c("intercept", "band:Small"), fixed = c(decay.intercept = 0.5)),
  null3), "full fit is aliased (z.band:Small is free")
stopifnot(logistic_credibility_lrt(
  dfit(decay = mid_decay, comp = matched3, z = c("intercept", "band:Small")),
  dfit(decay = mid_decay, comp = matched3, fixed = c(z.intercept = 0)))$df == 2)
# A free column whose design entry is exactly 0 on every row its part acts on
# is a null direction: `Z` acts on the Mid rows alone (the others' complement
# is exp(0) = 1 and their one lag 1), where the standardised period is 0, so a
# free z.period is refused in either fit; with the Mid accounts training on
# either side of 2003 it is estimated.
period_fixture <- function(mid_year) {
  j <- 1:60
  mid <- j > 20 & j <= 40
  year <- ifelse(mid, mid_year(j), 2002 + 2 * (j %% 2))
  e <- ifelse(j <= 20, 10, ifelse(mid, 100, 1000))
  lag <- ifelse(mid, 0.55 + (j %% 9) * 0.13, 1)
  y <- ifelse(mid, 0.3 * 1.55 + 0.7 * lag, 1) + 0.04 * sin(j * 1.74)
  experience_panel(rep(sprintf("acc%02d", j), each = 2), c(rbind(year - 1, year)), rep(e, each = 2),
                   c(rbind(lag, y)), is_train = rep(c(FALSE, TRUE), 60), max_lags = 1, exposure_bands = 3)
}
pfit <- function(q, z = "intercept", fix = NULL) {
  logistic_credibility(q, n_starts = 3, weight_exponent = 0, bounds = list(log_shape = c(-5, 12)),
    complement_features = c("intercept", "band:Mid"), decay_features = NULL, z_features = z,
    fixed = c(complement.intercept = 0, fix))
}
pq <- period_fixture(function(j) 2003)
p_train <- which(pq$is_train)
stopifnot(all((pq$period_std[p_train] == 0) == (pq$exposure_band_labels[p_train] == "Mid")))
p_full <- pfit(pq)
p_null <- pfit(pq, fix = c(z.intercept = 0))
t <- logistic_credibility_lrt(p_full, p_null)
stopifnot(t$df == 1, isFALSE(t$boundary))
near(t$statistic, 51.736022779101, rel = 0, abs = 1e-6)
near(t$p_value, 6.3487178172104e-13, rel = 1e-6, abs = 0)
p_extra <- pfit(pq, z = c("intercept", "period"))
null_direction <- "z.period is free but its design entry is 0 on every estimation row that the z part acts on"
expect_error_like(logistic_credibility_lrt(p_extra, p_null), paste0("full fit is aliased (", null_direction))
expect_error_like(logistic_credibility_lrt(p_extra, p_full), paste0("full fit is aliased (", null_direction))
expect_error_like(logistic_credibility_lrt(p_full, p_extra), paste0("restricted fit is aliased (", null_direction))
p_offset <- pfit(pq, z = c("intercept", "band:Small"), fix = c(z.intercept = 0, "z.band:Small" = 1))
t <- logistic_credibility_lrt(p_full, p_offset)
stopifnot(t$df == 1)
near(t$statistic, 51.736022779101, rel = 0, abs = 1e-6)
p_period_full <- pfit(pq, z = c("intercept", "period"), fix = c(z.period = 1))
p_period_null <- pfit(pq, z = c("intercept", "period"), fix = c(z.intercept = 0, z.period = 1))
for (pair in list(list(p_full, p_period_null), list(p_period_full, p_null))) {
  t <- logistic_credibility_lrt(pair[[1]], pair[[2]])
  stopifnot(t$df == 1, isFALSE(t$boundary))
  near(t$statistic, 51.736022779101, rel = 0, abs = 1e-6)
}
pq <- period_fixture(function(j) 2002 + 2 * (j %% 2))
t <- logistic_credibility_lrt(pfit(pq, z = c("intercept", "period")), pfit(pq, fix = c(z.intercept = 0)))
stopifnot(t$df == 2)
near(t$statistic, 52.260797429755, rel = 0, abs = 1e-6)
flat <- function(q, w = 1, fixed = NULL) {
  logistic_credibility(q, complement_features = "intercept", z_features = "intercept",
                       decay_features = NULL, weight_exponent = w, fixed = fixed, n_starts = 3)
}
uniform <- vapply(c(0.1, 1), function(value) {
  q <- mk(e = rep(value, 40))
  t <- logistic_credibility_lrt(flat(q), flat(q, fixed = c(z.intercept = 0)))
  stopifnot(isFALSE(t$weighted), t$df == 1)
  t$statistic
}, numeric(1))
near(uniform[1], 4.172748, rel = 0, abs = 1e-5)
near(uniform[2], uniform[1], rel = 0, abs = 1e-8)
tiny <- rep(1, 40)
tiny[2] <- 1e-14
q <- mk(e = tiny)
stopifnot(isTRUE(logistic_credibility_lrt(flat(q), flat(q, fixed = c(z.intercept = 0)))$weighted))
expect_error_like(logistic_credibility_lrt(flat(q), flat(q, w = 0.98, fixed = c(z.intercept = 0))),
                  "case weights")
a <- b <- ratios
a[40] <- 1e-12
b[40] <- 2e-12
expect_error_like(logistic_credibility_lrt(flat(mk(y = a)), flat(mk(y = b), fixed = c(z.intercept = 0))),
                  "different responses")

slope <- logistic_credibility(
  panel, complement_features = "intercept", decay_features = NULL,
  fixed = c(z.log_lookback_exposure = s$sd)
)
near(slope$raw_z_coefficients[["b"]], 1, rel = 0, abs = 1e-12)
stopifnot(is.nan(slope$standard_errors[["z.log_lookback_exposure"]]))

# New rows scored with the training standardisation.
new <- experience_panel_new(
  panel, c("NEW", rep("A", 6)), c(2005, 2000:2005),
  c(500, exposure[1:5], 150), c(0, ratios[1:5], 0)
)
pred <- logistic_credibility_predict(full, new)
row_new <- which(new$accounts == "NEW")
row_a <- which(new$accounts == "A" & new$periods == 2005)
stopifnot(length(row_new) == 1L, length(row_a) == 1L)
stopifnot(pred$z[row_new] == 0, pred$z[row_a] > 0)
near(pred$rate[row_new], pred$complement[row_new], rel = 1e-15)

# Priors, the geometric blend, banded decay and a fixed complement.
map4 <- logistic_credibility(panel, priors = "listing_4")
stopifnot(map4$log_prior < 0)
near(map4$log_posterior, map4$log_likelihood + map4$log_prior, rel = 1e-12)
custom <- logistic_credibility(
  panel, priors = list(preset = "listing_2", z.log_lookback_exposure = c(1, 0.1), log_shape = NULL)
)
stopifnot(abs(custom$coefficients[["z.log_lookback_exposure"]] - 1) < 0.35)
geo <- logistic_credibility(panel, blend = "geometric", decay_features = "bands")
stopifnot(identical(tail(names(geo$coefficients), 3),
                    c("decay.band:Small", "decay.band:Mid", "decay.band:Large")))
fixed <- logistic_credibility(panel, complement = "fixed",
                              fixed_complement = rep(0.75, panel$n_rows))
stopifnot(names(fixed$coefficients)[1] == "z.intercept")
stopifnot(all(fixed$components$complement == 0.75))

# Errors.
expect_error_like(logistic_credibility(panel, complement = "fixed"), "fixed_complement")
expect_error_like(logistic_credibility(panel, priors = "flat"), "preset")
expect_error_like(logistic_credibility(panel, z_features = c("intercept", "size")),
                  "unknown credibility feature")
expect_error_like(logistic_credibility(panel, fixed = c(z.slope = 1)), "not a parameter")
bad <- ratios
bad[2] <- 0
bad_panel <- experience_panel(accounts, periods, exposure, bad,
                              is_train = periods > 2000, max_lags = 3)
expect_error_like(logistic_credibility(bad_panel), "positive response")

# The geometric blend logs the decayed rate: lags 1 and 9, Z = 1/2, complement 1.
g_accounts <- c("A", "A", "A", "B", "B", "B", "C", "C", "C", "D")
g_periods <- c(1, 2, 3, 1, 2, 3, 1, 2, 3, 3)
g_values <- c(1, 9, 2, 0, 0, 3, 0, 4, 1, 5)
g_panel <- experience_panel(g_accounts, g_periods, rep(10, 10), g_values,
                            is_train = g_periods == 3, max_lags = 2)
g_row <- function(a) which(g_panel$accounts == a & g_panel$periods == 3)
g_complement <- rep(1, g_panel$n_rows)
g_complement[g_row("D")] <- 1e-10
g <- logistic_credibility_evaluate(
  g_panel, c(0, 1), blend = "geometric", complement = "fixed",
  z_features = "intercept", decay_features = NULL, fixed_complement = g_complement
)$components
near(g$experience[g_row("A")], 5, rel = 1e-15)
near(g$rate[g_row("A")], sqrt(5), rel = 1e-15)
stopifnot(g$experience[g_row("B")] == 0)
near(g$rate[g_row("B")], 1e-4, rel = 1e-12)
near(g$rate[g_row("C")], sqrt(2), rel = 1e-15)
# No history: Z = 0 and the supplied complement exactly.
stopifnot(g$z[g_row("D")] == 0, g$rate[g_row("D")] == 1e-10)
