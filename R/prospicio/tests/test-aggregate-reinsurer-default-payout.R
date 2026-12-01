library(prospicio)
source(file.path(local({ f <- grep("^--file=", commandArgs(FALSE), value = TRUE); if (length(f)) dirname(sub("^--file=", "", f[1])) else file.path("R", "prospicio", "tests") }), "helper.R"))

# Reinsurer default over a long payout (reinsurer_payout(), payout_layer(),
# apply_panel_payout(), panel_by_reinsurer_payout(), #1231): a one-period
# payout drawing as apply_panel() and panel_by_reinsurer() do, bit for bit,
# per-layer patterns with collateral on what is still unpaid, the credit
# loss's mean against the closed form, a pattern that sums to 1 only within
# the tolerance, and the errors.
col <- function(pd, ...) marginal(pd, list(...))@draws
same <- function(a, b) {
  stopifnot(identical(a@dims, b@dims), identical(a@keys, b@keys))
  stopifnot(identical(draw_matrix(a), draw_matrix(b)))
}
ab_tower <- reinsurance_tower(list(xol_layer("A", 10, 10), xol_layer("B", 20, 20)))

# One period is apply_panel() and panel_by_reinsurer(), bit for bit, with the
# pattern given as a double or as an integer.
years <- apply_tower(ab_tower, as.double((37 * (0:399)) %% 61))
panel <- reinsurer_panel(list(
  reinsurer("Re A", 0.2, 0.4, collateral = 3, correlation = 0.3),
  reinsurer("Re B", 0.35, 0.1, correlation = 0.5)
))
panel <- panel_line(panel, c("Re A", "Re B", "Re A", "Re B"), c("A", "A", "B", "B"),
                    c(0.7, 0.3, 0.5, 0.5))
for (payout in list(reinsurer_payout(1), reinsurer_payout(c(1L)),
                    payout_layer(reinsurer_payout(1), "B", 1L))) {
  for (seed in c(0, 11)) {
    same(apply_panel_payout(panel, years, payout, seed = seed), apply_panel(panel, years, seed = seed))
    same(panel_by_reinsurer_payout(panel, years, payout, seed = seed),
         panel_by_reinsurer(panel, years, seed = seed))
  }
}

# Re A certainly defaults, in period 1, and owes everything.
small <- apply_tower(reinsurance_tower(list(xol_layer("10x10", 10, 10))), c(15, 30))
certain <- panel_line(reinsurer_panel(list(reinsurer("Re A", 1, 0))), "Re A", "10x10", 1)
after <- apply_panel_payout(certain, small, reinsurer_payout(c(0.25, 0.75)), seed = 7)
stopifnot(identical(col(after, "credit_loss", "10x10"), c(5, 10)))
by <- panel_by_reinsurer_payout(certain, small, reinsurer_payout(c(0.25, 0.75)), seed = 7)
stopifnot(identical(col(by, "default", "Re A"), c(1, 1)))
stopifnot(identical(col(by, "exposure", "Re A"), c(5, 10)))

# Every year cedes 10 to A (paid 0.6, 0.4) and 20 to B (paid 0.1, 0.2, 0.3,
# 0.4), so what is unpaid from period k on is E_k = 30, 22, 14, 8; the
# collateral of 10 covers all of period 4's.
p <- 0.3
r <- 0.4
cl <- 10
n <- 20000
payout_ab <- payout_layer(reinsurer_payout(c(0.6, 0.4)), "B", c(0.1, 0.2, 0.3, 0.4))
stopifnot(identical(payout_ab@shares, c(0.6, 0.4)))
stopifnot(identical(payout_ab@layers, list(B = c(0.1, 0.2, 0.3, 0.4))))
stopifnot(identical(payout_ab@periods, 4L))
stopifnot(identical(reinsurer_payout(1)@layers, setNames(list(), character())))
# Several layers at once, one pattern each.
two <- payout_layer(reinsurer_payout(1), c("A", "B"), list(c(0.5, 0.5), c(0.2, 0.3, 0.5)))
stopifnot(identical(names(two@layers), c("A", "B")), identical(two@periods, 3L))
stopifnot(any(grepl("4 periods", capture.output(print(payout_ab)), fixed = TRUE)))

panel_ab <- panel_line(reinsurer_panel(list(reinsurer("Re A", p, r, collateral = cl))),
                       "Re A", c("A", "B"), 1)
flat <- apply_tower(ab_tower, rep(40, n))
after <- apply_panel_payout(panel_ab, flat, payout_ab, seed = 5)
by <- panel_by_reinsurer_payout(panel_ab, flat, payout_ab, seed = 5)
owed <- pmax(c(30, 0.4 * 10 + 0.9 * 20, 0.7 * 20, 0.4 * 20) - cl, 0)
loss <- col(by, "credit_loss", "Re A")
exposure <- col(by, "exposure", "Re A")
default <- col(by, "default", "Re A")
stopifnot(all(default %in% c(0, 1)))
stopifnot(all(vapply(exposure, function(e) any(abs(e - owed) <= 1e-12), logical(1))))
near_abs(loss, default * (1 - r) * exposure, 1e-12)
# A default in period 4 owes 8, under the collateral: a default with no
# credit loss.
stopifnot(any(default == 1 & loss == 0))
near_abs(col(after, "credit_loss", "A") + col(after, "credit_loss", "B"), loss, 1e-12)
near_abs(col(after, "recovered", "A") + col(after, "credit_loss", "A"), 10, 1e-12)
near_abs(col(after, "recovered", "B") + col(after, "credit_loss", "B"), 20, 1e-12)
# Means against the closed form: the reinsurer first defaults in period k
# with probability (1 - p)^(k - 1) p.
first <- (1 - p)^(0:3) * p
losses <- (1 - r) * owed
expected <- sum(first * losses)
se <- sqrt((sum(first * losses^2) - expected^2) / n)
stopifnot(abs(mean(loss) - expected) <= 4 * se)
p_default <- 1 - (1 - p)^4
stopifnot(abs(mean(default) - p_default) <= 4 * sqrt(p_default * (1 - p_default) / n))
# Period 1 draws as panel_by_reinsurer() does: the later periods only add
# defaults.
one_year <- col(panel_by_reinsurer(panel_ab, flat, seed = 5), "default", "Re A")
stopifnot(all(default >= one_year), sum(default) > sum(one_year))

# A pattern summing to 1 only within the tolerance never recovers less than
# nothing; nothing is paid in period 1, so a period-2 default owes it all.
big <- apply_tower(reinsurance_tower(list(xol_layer("big", 1e9, 0))), rep(2e9, 2000))
half <- panel_line(reinsurer_panel(list(reinsurer("Re A", 0.5, 0))), "Re A", "big", 1)
after <- apply_panel_payout(half, big, reinsurer_payout(c(0, 0.6, 0.4000000005)), seed = 1)
stopifnot(min(col(after, "recovered", "big")) >= 0, max(col(after, "credit_loss", "big")) <= 1e9)
stopifnot(any(col(after, "credit_loss", "big") == 1e9))

# Errors.
expect_error_like(reinsurer_payout(numeric()), "at least one period")
expect_error_like(reinsurer_payout(c(-0.1, 1.1)), "finite and non-negative")
expect_error_like(reinsurer_payout(c(Inf, 0)), "finite and non-negative")
expect_error_like(reinsurer_payout(c(0.5, 0.4)), "sum to 1")
expect_error_like(reinsurer_payout(c(0.5, 0.5 + 1e-6)), "sum to 1")
invisible(reinsurer_payout(c(0.5, 0.5 + 1e-12)))
expect_error_like(reinsurer_payout(NA_real_), "without NA or NaN")
expect_error_like(reinsurer_payout(c(0.5, NaN, 0.5)), "without NA or NaN")
expect_error_like(reinsurer_payout(NA), "numeric vector")
expect_error_like(reinsurer_payout(factor(1)), "numeric vector")
expect_error_like(reinsurer_payout("1"), "numeric vector")
expect_error_like(reinsurer_payout(TRUE), "numeric vector")
expect_error_like(reinsurer_payout(matrix(c(0.25, 0.75), 1, 2)), "not a matrix or array")
expect_error_like(reinsurer_payout(array(c(0.25, 0.75), c(1, 1, 2))), "not a matrix or array")
expect_error_like(payout_layer(reinsurer_payout(1), "A", matrix(c(0.25, 0.75), 2, 1)), "not a matrix or array")
expect_error_like(payout_layer(reinsurer_payout(1), c("A", "B"), list(1, matrix(1))), "not a matrix or array")
expect_error_like(payout_layer(reinsurer_payout(1), "", 1), "layer name")
expect_error_like(payout_layer(reinsurer_payout(1), c("A", "A"), list(1, 1)), "already has a pattern")
expect_error_like(payout_layer(reinsurer_payout(1), "A", c(0.5, NA)), "without NA or NaN")
expect_error_like(payout_layer(reinsurer_payout(1), "A", factor(1)), "numeric vector")
expect_error_like(payout_layer(reinsurer_payout(1), NA_character_, 1), "layer names")
expect_error_like(payout_layer(reinsurer_payout(1), 1, 1), "layer names")
expect_error_like(payout_layer(reinsurer_payout(1), c("A", "B"), 1), "one per layer")
expect_error_like(payout_layer(list(), "A", 1), "reinsurer_payout")
unknown <- payout_layer(reinsurer_payout(1), "Z", c(0.5, 0.5))
expect_error_like(apply_panel_payout(panel_ab, small, unknown), "not a layer")
expect_error_like(panel_by_reinsurer_payout(panel_ab, small, unknown), "not a layer")
ab_years <- apply_tower(ab_tower, c(15, 30))
term <- apply_tower_term(ab_tower, list(events_from_years(list(15)), events_from_years(list(25))))
expect_error_like(apply_panel_payout(panel_ab, term, payout_ab), "term")
expect_error_like(panel_by_reinsurer_payout(panel_ab, term, payout_ab), "term")
expect_error_like(apply_panel_payout(panel_ab, ab_years, c(0.5, 0.5)), "reinsurer_payout")
expect_error_like(panel_by_reinsurer_payout(panel_ab, ab_years, NULL), "reinsurer_payout")
expect_error_like(apply_panel_payout(panel_ab, ab_years, payout_ab, seed = -1), "seed")
expect_error_like(apply_panel_payout(panel_ab, ab_years, payout_ab, seed = 1.5), "seed")
expect_error_like(apply_panel_payout(panel_ab, 1, payout_ab), "predictive_distribution")
