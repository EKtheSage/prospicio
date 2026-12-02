library(prospicio)
source(file.path(local({ f <- grep("^--file=", commandArgs(FALSE), value = TRUE); if (length(f)) dirname(sub("^--file=", "", f[1])) else file.path("R", "prospicio", "tests") }), "helper.R"))

# Set-off and default factor bindings (panel_setoff(), panel_with_setoff(),
# panel_factor(), panel_with_factor() and the panel's setoff and factor
# properties, #1243). Expected values are the Rust doc example's, worked by
# hand from docs/design/reinsurer-default.md decision (c), or, for the
# seeded Student t and Clayton draws, computed once from the Rust core and
# written here (the Python and JavaScript tests carry the same numbers).
col <- function(pd, ...) marginal(pd, list(...))@draws

# The Rust doc example: a reinstatement at 100% of a premium of 4, so a
# loss of 5 owes 2, set off against the ceded 5.
years <- apply_tower(reinsurance_tower(list(
  xol_layer("10x10", 10, 10, premium = 4, reinstatement_rates = 1)
)), 15)
certain <- panel_line(reinsurer_panel(list(reinsurer("Re A", 1, 0))), "Re A", "10x10", 1)
stopifnot(identical(col(apply_panel(certain, years, seed = 7), "credit_loss", "10x10"), 5))
with_rp <- panel_with_setoff(certain, panel_setoff(reinstatement_premiums = TRUE))
stopifnot(identical(col(apply_panel(with_rp, years, seed = 7), "credit_loss", "10x10"), 3))

# Two layers: "A" cedes 5 and owes 2; "B" cedes nothing. Per layer, B's
# unpaid 3 has nothing to set off on B; counterparty, 5 - (2 + 3) = 0.
two <- apply_tower(reinsurance_tower(list(
  xol_layer("A", 10, 10, premium = 4, reinstatement_rates = 1),
  xol_layer("B", 20, 30, premium = 6, reinstatement_rates = 1)
)), 15)
both <- panel_line(reinsurer_panel(list(reinsurer("Re A", 1, 0))), "Re A", c("A", "B"), 1)
credit <- function(setoff) {
  after <- apply_panel(panel_with_setoff(both, setoff), two, seed = 7)
  col(after, "credit_loss", "A") + col(after, "credit_loss", "B")
}
stopifnot(identical(credit(panel_setoff(reinstatement_premiums = TRUE, unpaid_premiums = c(B = 3))), 3))
stopifnot(identical(credit(panel_setoff("counterparty", reinstatement_premiums = TRUE,
                                        unpaid_premiums = c(B = 3L))), 0))
stopifnot(identical(credit(panel_setoff()), 5))
stopifnot(identical(credit(panel_setoff(unpaid_premiums = c(A = 1))), 4))
# A kind the result does not have counts as 0.
for (flag in c("swing_premiums", "ceding_commissions", "brokerage", "profit_commissions",
               "no_claims_bonuses")) {
  args <- list(reinstatement_premiums = TRUE)
  args[[flag]] <- TRUE
  stopifnot(identical(credit(do.call(panel_setoff, args)), 3))
}

# The properties, in the fixed order of the kinds and the order given.
s <- panel_setoff("counterparty", no_claims_bonuses = TRUE, reinstatement_premiums = TRUE,
                  brokerage = TRUE, unpaid_premiums = c(B = 3, A = 1.5), swing_paid = c(A = 2))
stopifnot(identical(s@scope, "counterparty"))
stopifnot(identical(s@counts, c("reinstatement_premium", "brokerage", "no_claims_bonus")))
stopifnot(identical(s@unpaid_premiums, c(B = 3, A = 1.5)))
stopifnot(identical(s@swing_paid, c(A = 2)))
none <- panel_setoff()
stopifnot(identical(none@scope, "per_layer"), identical(none@counts, character()))
stopifnot(length(none@unpaid_premiums) == 0, length(none@swing_paid) == 0)
all_kinds <- panel_setoff(reinstatement_premiums = TRUE, swing_premiums = TRUE,
                          ceding_commissions = TRUE, brokerage = TRUE,
                          profit_commissions = TRUE, no_claims_bonuses = TRUE)
stopifnot(identical(all_kinds@counts, c("reinstatement_premium", "swing_premium",
                                        "ceding_commission", "brokerage", "profit_commission",
                                        "no_claims_bonus")))
stopifnot(is.null(certain@setoff))
stopifnot(identical(with_rp@setoff@counts, "reinstatement_premium"))
stopifnot(any(grepl("counterparty, counting reinstatement_premium", capture.output(print(s)))))

# Seeded factor draws, computed once from the Rust core (seed 7).
eight <- apply_tower(reinsurance_tower(list(xol_layer("10x10", 10, 10))),
                     c(5, 12, 15, 18, 20, 25, 30, 40))
ceded <- col(eight, "ceded", "10x10")
fp <- reinsurer_panel(list(reinsurer("Re A", 0.3, 0.4, correlation = 0.5),
                           reinsurer("Re B", 0.2, 0.2, collateral = 1, correlation = 0.3)))
fp <- panel_line(fp, c("Re A", "Re B"), "10x10", c(0.6, 0.4))
expected <- list(
  gaussian = list(a = c(0, 0, 0, 1, 1, 1, 1, 0), b = rep(0, 8)),
  student_t = list(a = c(0, 0, 1, 0, 0, 1, 1, 1), b = c(0, 0, 0, 0, 0, 0, 1, 1)),
  clayton = list(a = c(0, 0, 0, 0, 0, 1, 1, 1), b = c(0, 0, 0, 0, 0, 0, 1, 1))
)
factors <- list(panel_factor(), panel_factor("student_t", df = 4), panel_factor("clayton", theta = 2L))
for (f in factors) {
  p <- panel_with_factor(fp, f)
  stopifnot(identical(p@factor@kind, f@kind))
  by <- panel_by_reinsurer(p, eight, seed = 7)
  want <- expected[[f@kind]]
  stopifnot(identical(col(by, "default", "Re A"), want$a))
  stopifnot(identical(col(by, "default", "Re B"), want$b))
  # By hand: (1 - 0.4) 0.6 X for Re A and (1 - 0.2) (0.4 X - 1)^+ for Re B.
  near_abs(col(apply_panel(p, eight, seed = 7), "credit_loss", "10x10"),
           want$a * 0.6 * 0.6 * ceded + want$b * 0.8 * pmax(0.4 * ceded - 1, 0), 1e-12)
  # A one-period payout draws as apply_panel() does under any factor.
  stopifnot(identical(col(apply_panel_payout(p, eight, reinsurer_payout(1), seed = 7), "credit_loss", "10x10"),
                      col(apply_panel(p, eight, seed = 7), "credit_loss", "10x10")))
}
stopifnot(identical(fp@factor@kind, "gaussian"), is.na(fp@factor@df), is.na(fp@factor@theta))
t4 <- panel_factor("student_t", df = 4L)
stopifnot(identical(t4@df, 4), is.na(t4@theta))
stopifnot(identical(panel_factor("clayton", theta = 0.5)@theta, 0.5))
stopifnot(identical(capture.output(print(t4)), "<panel_factor> student_t, df 4"))

# The Gaussian writes nothing; a t factor and a set-off are saved and read
# back. The text is Rust's Panel::to_json.
gauss <- panel_with_factor(fp, panel_factor("gaussian"))
stopifnot(identical(panel_to_json(gauss), panel_to_json(fp)))
stopifnot(grepl("\"format_version\":1", panel_to_json(fp), fixed = TRUE))
stopifnot(identical(
  panel_to_json(panel_with_factor(fp, t4)),
  paste0('{"factor":{"df":4.0,"kind":"student_t"},"format":"risk_rs.panel","format_version":3,',
         '"lines":[{"layer":"10x10","line":0.6,"reinsurer":"Re A"},{"layer":"10x10","line":0.4,"reinsurer":"Re B"}],',
         '"reinsurers":[{"collateral":0.0,"correlation":0.5,"name":"Re A","probability":0.3,"recovery":0.4},',
         '{"collateral":1.0,"correlation":0.3,"name":"Re B","probability":0.2,"recovery":0.2}]}')
))
saved <- panel_with_factor(panel_with_setoff(fp, s), panel_factor("clayton", theta = 2))
back <- panel_from_json(panel_to_json(saved))
stopifnot(identical(back@setoff@counts, s@counts), identical(back@setoff@unpaid_premiums, s@unpaid_premiums))
stopifnot(identical(back@setoff@swing_paid, s@swing_paid), identical(back@setoff@scope, "counterparty"))
stopifnot(identical(back@factor@kind, "clayton"), identical(back@factor@theta, 2))
stopifnot(grepl("\"format_version\":2", panel_to_json(panel_with_setoff(fp, s)), fixed = TRUE))

# Rust's checks.
expect_error_like(panel_factor("student_t", df = 0.24), "df")
expect_error_like(panel_factor("student_t", df = Inf), "df")
expect_error_like(panel_factor("clayton", theta = 0), "theta")
expect_error_like(panel_factor("clayton", theta = 1e-310), "theta")
expect_error_like(panel_factor("clayton", theta = -Inf), "theta")
stopifnot(identical(panel_factor("student_t", df = 0.25)@df, 0.25))
stopifnot(identical(panel_factor("clayton", theta = .Machine$double.xmin)@theta, .Machine$double.xmin))
expect_error_like(panel_setoff(unpaid_premiums = c(A = -1)), "finite and non-negative")
expect_error_like(panel_setoff(unpaid_premiums = c(A = Inf)), "finite and non-negative")
expect_error_like(panel_setoff(unpaid_premiums = c(A = 1, A = 2)), "already has")
expect_error_like(panel_setoff(swing_paid = stats::setNames(1, "")), "needs a layer name")
expect_error_like(panel_setoff("both"), "scope must be")
expect_error_like(panel_factor("normal"), "kind must be")
expect_error_like(apply_panel(panel_with_setoff(certain, panel_setoff(unpaid_premiums = c(C = 1))),
                              years, seed = 7), "C")

# What R would coerce is refused, not read.
flag_args <- c("reinstatement_premiums", "swing_premiums", "ceding_commissions", "brokerage",
               "profit_commissions", "no_claims_bonuses")
for (bad in list(1, 0L, "TRUE", NA, c(TRUE, FALSE), matrix(TRUE), logical(0), factor("TRUE"))) {
  for (flag in flag_args) {
    args <- list()
    args[[flag]] <- bad
    expect_error_like(do.call(panel_setoff, args), sprintf("%s must be TRUE or FALSE", flag))
  }
}
for (bad in list(factor(c(A = "1")), c(A = "1"), c(A = TRUE), c(A = NA_real_), c(A = NaN))) {
  expect_error_like(panel_setoff(unpaid_premiums = bad), "unpaid_premiums must be a numeric vector")
  expect_error_like(panel_setoff(swing_paid = bad), "swing_paid must be a numeric vector")
}
expect_error_like(panel_setoff(unpaid_premiums = matrix(1, dimnames = list("A", NULL))),
                  "not a matrix or array")
expect_error_like(panel_setoff(unpaid_premiums = 1), "named by layer")
expect_error_like(panel_setoff(unpaid_premiums = stats::setNames(c(1, 2), c("A", NA))), "named by layer")
for (bad in list(1, NA_character_, c("per_layer", "counterparty"), factor("per_layer"))) {
  expect_error_like(panel_setoff(bad), "scope must be a single string")
  expect_error_like(panel_factor(bad), "kind must be a single string")
}
for (bad in list(factor("4"), "4", TRUE, NA_real_, NaN, c(4, 5), matrix(4), array(4, c(1, 1, 1)))) {
  expect_error_like(panel_factor("student_t", df = bad), "df must be a single number")
  expect_error_like(panel_factor("clayton", theta = bad), "theta must be a single number")
}
expect_error_like(panel_factor("student_t"), "needs df")
expect_error_like(panel_factor("clayton"), "needs theta")
expect_error_like(panel_factor("gaussian", df = 4), "takes neither")
expect_error_like(panel_factor("student_t", df = 4, theta = 2), "takes df, not theta")
expect_error_like(panel_factor("clayton", df = 4, theta = 2), "takes theta, not df")
expect_error_like(panel_with_setoff(certain, "per_layer"), "setoff must be a panel_setoff")
expect_error_like(panel_with_factor(certain, "student_t"), "factor must be a panel_factor")
expect_error_like(panel_with_setoff("panel", s), "panel must be a reinsurer_panel")
expect_error_like(panel_with_factor("panel", t4), "panel must be a reinsurer_panel")

# A named flag counts as its unnamed value: c() must not name the kind
# "brokerage.selected".
named <- panel_setoff(brokerage = c(selected = TRUE), reinstatement_premiums = c(x = FALSE))
stopifnot(identical(named@counts, panel_setoff(brokerage = TRUE)@counts))
stopifnot(identical(named@counts, "brokerage"))
expect_error_like(panel_setoff(brokerage = c(selected = 1)), "brokerage must be TRUE or FALSE")
expect_error_like(panel_setoff(brokerage = c(a = TRUE, b = FALSE)), "brokerage must be TRUE or FALSE")
stopifnot(identical(structural_reinsurer("Re A", 0.1, 50, 0.2, pro_rata_estate = c(y = TRUE))@pro_rata_estate, TRUE))
