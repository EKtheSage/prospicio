# The investor's annual amounts and monthly cash flows after outwards cover (#1384).
suppressMessages(library(prospicio))
source(file.path(local({ f <- grep("^--file=", commandArgs(FALSE), value = TRUE); if (length(f)) dirname(sub("^--file=", "", f[1])) else file.path("R", "prospicio", "tests") }), "helper.R"))

qs <- with_brokerage(with_ceding_commission(with_deposit_premium(quota_share("QS", 0.5), 100), 0.2), 0.03)
xl <- xol_layer("cat", 10, 10, premium = 2, reinstatement_rates = 1)
tw <- inuring_tower(list(list(qs), list(xl)))
events <- event_set_from_long(c(2, 3, 4, 4, 4), c(30, 60, 30, 30, 60), 4)
result <- apply_tower(tw, events)
run <- deal_run_from_outwards("fund", tw, result, 100, inception = 3)
stopifnot(run$ptr$inception() == 3)
p <- c(48, 47, 46, 46)
loss <- c(0, 10, 20, 40)
near(run$ptr$premium(), p)
near(run$ptr$loss(), loss)
amounts <- book_amounts(deal_book(run))
k <- amounts@keys
near(draw_matrix(amounts)[, k$item == "ceding_commission" & k$deal == "fund"], rep(-10, 4))
near(draw_matrix(amounts)[, k$item == "margin" & k$deal == "fund"], c(58, 47, 36, 16))
rates <- deal_cashflow_rates(run)
near(rates$loss_ratio, loss / p)
near(rates$commission, -10 / p)
near(deal_run_from_tower("cat", tw, result, "cat")$ptr$premium(), c(2, 3, 4, 4))

terms <- cashflow_terms(100, 2, c(1, 1), c(0.5, 1), c(0.25, 1),
                        cashflow_requirement(c(written = 1.25)),
                        commutation_requirement = cashflow_requirement(c(outstanding = 1)),
                        deduct_commission = TRUE, opening_share = 0.1)
out <- cashflow_run_deal(terms, run)
near(out$opening, p * 0.1)
near(rowSums(out$flows), c(58, 47, 36, 16))
with_flows <- deal_run_from_outwards("fund", tw, result, 100, terms = terms, cashflows = out)
near(book_cashflows(deal_book(with_flows))$flows, out$flows)
for (gross in c(-1, 0, Inf, NaN)) {
  expect_error_like(deal_run_from_outwards("fund", tw, result, gross), "gross_premium")
}
expect_error_like(deal_run_from_outwards("fund", tw, result, c(90, 100)), "one gross_premium")
expect_error_like(deal_run_from_outwards("fund", tw, aggregate(result, keep = "kind"), 100), "tower")
bad <- deal_run_from_outwards("fund", tw, result, 53)
near(bad$ptr$premium(), c(1, 0, -1, -1))
expect_error_like(deal_cashflow_rates(bad), "positive premium")
expect_error_like(cashflow_run_deal(terms, bad), "simulation 1")

# Crossing a progress boundary must not restart the premium or the loss at row 1.
local({
  years <- apply_tower(tw, c(rep(0, 256), 30))
  many <- deal_run_from_outwards("fund", tw, years, 100)
  reports <- numeric()
  old <- options(prospicio.progress = function(done, total) {
    stopifnot(total == 257)
    reports <<- c(reports, done)
    TRUE
  })
  on.exit(options(old))
  flows <- cashflow_run_deal(terms, many)
  near(reports, c(0, 256, 257))
  near(rowSums(flows$flows), c(rep(58, 256), 47))
  options(prospicio.progress = function(done, total) done < 256)
  expect_error_like(cashflow_run_deal(terms, many), "run cancelled")
})
