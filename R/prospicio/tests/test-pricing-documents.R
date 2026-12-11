library(prospicio)
source(file.path(local({ f <- grep("^--file=", commandArgs(FALSE), value = TRUE); if (length(f)) dirname(sub("^--file=", "", f[1])) else file.path("R", "prospicio", "tests") }), "helper.R"))

# Saved documents of pricing inputs (#1320): payment patterns, monthly
# patterns, cash flow terms and cat bonds, the twin of
# python/tests/test_pricing_documents.py.

bump <- function(text, from, to) sub(from, to, text, fixed = TRUE)

# A payment pattern reloads bit for bit: these shares sum to 1 only within
# rounding, and dividing them by their sum again would move the last bits.
p <- payment_pattern(c(1, 2, 3, 4), c(0.3, 0.3, 0.3, 0.1))
text <- payment_pattern_to_json(p)
back <- payment_pattern_from_json(text)
stopifnot(is.character(text), length(text) == 1L,
          grepl("\"format\":\"risk_rs.payment_pattern\"", text, fixed = TRUE),
          identical(back, p), inherits(back, "payment_pattern"),
          identical(payment_pattern_to_json(back), text))
expect_error_like(payment_pattern_from_json(bump(text, "[1.0,2.0", "[2.0,1.0")),
                  "strictly increasing")
expect_error_like(payment_pattern_from_json(bump(text, "\"format_version\":1",
                                                 "\"format_version\":2")),
                  "format_version 2")

# Monthly patterns.
pats <- cashflow_patterns_from_annual(rep(1, 24), payment_pattern(c(1, 2), c(0.5, 0.5)),
                                      written_timing = "at_start")
text <- cashflow_patterns_to_json(pats)
stopifnot(identical(cashflow_patterns_from_json(text), pats))
expect_error_like(cashflow_patterns_from_json(bump(text, "\"format_version\":1",
                                                   "\"format_version\":0")),
                  "format_version 0")
expect_error_like(cashflow_patterns_to_json(list(written = 1, earned = c(1, 1), paid = 1)),
                  "months")

# Cash flow terms with every rule away from its default, and with none.
full <- cashflow_terms(
  123.45, 6, rep(1, 10), pmin((1:10) / 3, 1), pmin((1:10) / 7, 1),
  cashflow_requirement(c("unearned-premium" = 0.3, reserve = 0.1 + 0.2), floor = 1.5,
                       limit = c(1.2, 1.5)),
  commutation_requirement = cashflow_requirement(c(outstanding = 1.1)),
  collected_rate = 0.85, deduct_commission = TRUE, lag = 2,
  adjustments = list(cashflow_adjustment(3, 0.25, less_commission = TRUE, base = "to-date")),
  funding_dates = list(every = 2, first = 1), funding_rule = "obligation-increase",
  premium_offset = 0.9, reference = "running-max", funding_source = "operating-first",
  collateral_release = c(2, 4), annual_yield = 0.04, interest_basis = "opening",
  opening_fixed = 10, opening_share = 0.05, expense_rate = 0.015, buffer_months = 3,
  buffer_paid = TRUE, buffer_expenses = TRUE, equity_release = "at-commutation",
  fee = list(c(0, 0.15), c(0.1, 0.2)), fee_basis = "profit-over-premium"
)
plain <- cashflow_terms(100, 3, rep(1, 3), (1:3) / 3, (1:3) / 3,
                        cashflow_requirement(c(outstanding = 1)))
for (terms in list(full, plain)) {
  text <- cashflow_terms_to_json(terms)
  back <- cashflow_terms_from_json(text)
  stopifnot(inherits(back, "cashflow_terms"),
            identical(cashflow_terms_to_json(back), text),
            identical(cashflow_run(back, c(0.7, 1.4), 0.1)$flows,
                      cashflow_run(terms, c(0.7, 1.4), 0.1)$flows))
}
# A premium the constructor refuses is refused on reading with its error.
text <- cashflow_terms_to_json(plain)
expect_error_like(cashflow_terms_from_json(bump(text, "\"premium\":100.0", "\"premium\":0.0")),
                  "premium")
expect_error_like(cashflow_terms_from_json(bump(text, "risk_rs.cashflow_terms",
                                                "risk_rs.deal_run")),
                  "not a risk_rs.cashflow_terms document")

# Cat bonds, each trigger.
bonds <- list(
  cat_bond("indemnity", 10, 20),
  cat_bond("modelled_loss", 10, 20, basis = "aggregate", principal = 5),
  cat_bond("industry_index", 50, 150, weights = c(0.1, 0.05), principal = 100),
  cat_bond("parametric", 0.1, 0.9, weights = c(1, 1 / 3),
           payout = data.frame(measure = c(30, 45, 60), share = c(0, 0.4, 1)),
           principal = 50, term_years = 2)
)
for (bond in bonds) {
  text <- cat_bond_to_json(bond)
  stopifnot(identical(cat_bond_from_json(text), bond))
}
# A payout given with integer columns comes back as doubles: equal in value.
int_bond <- cat_bond("parametric", 0.1, 0.9, weights = c(1, 0.5),
                     payout = data.frame(measure = c(30L, 60L), share = c(0, 1)),
                     principal = 50, term_years = 2)
back <- cat_bond_from_json(cat_bond_to_json(int_bond))
stopifnot(isTRUE(all.equal(back, int_bond, check.attributes = FALSE)),
          is.double(back$payout$measure))
years <- list(list(c(800, 400)), list())
stopifnot(identical(cat_bond_apply(cat_bond_from_json(cat_bond_to_json(bonds[[3]])), years),
                    cat_bond_apply(bonds[[3]], years)))
expect_error_like(cat_bond_to_json(cat_bond("indemnity", 20, 10)), "attachment")
text <- cat_bond_to_json(bonds[[4]])
expect_error_like(cat_bond_from_json(bump(text, "\"term_years\":2", "\"term_years\":0")),
                  "term_years")
