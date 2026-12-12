library(prospicio)
source(file.path(local({ f <- grep("^--file=", commandArgs(FALSE), value = TRUE); if (length(f)) dirname(sub("^--file=", "", f[1])) else file.path("R", "prospicio", "tests") }), "helper.R"))

terms <- cashflow_terms(100, 3, rep(1, 3), (1:3) / 3, (1:3) / 3,
                        cashflow_requirement(c(reserve = 1)),
                        commutation_requirement = cashflow_requirement(c(outstanding = 1)))
run <- cashflow_run(terms, c(0.6, 1.5))
curve <- function(t) 1.05^(-t)
stopifnot(near_abs(npv_with(run$flows, curve),
                   npv(run$flows, run$months, 0.05, unit = "months"), 1e-11))
model <- vasicek(0.3, 0.04, 0.01, 0.02)
paths <- esg_simulate(esg(model), 1, 2, seed = 7)
d <- deflators(paths)
want <- rowSums(run$flows * d[, 1:3])
stopifnot(near_abs(npv_deflated(run$flows, paths), want, 1e-11),
          near_abs(npv_deflated(run$flows, d), want, 1e-11))
q <- esg_simulate(esg(model, step = "quarterly"), 1, 2, seed = 7)
expect_error_like(npv_deflated(run$flows, q), "monthly")
expect_error_like(npv_with(run$flows, function(t) 0), "positive")

late <- deal_run("late", c(10, 10), c(5, 5), inception = 1,
                 flows = rbind(c(-10, 12), c(-10, 12)), funded = c(0, 0), opening = c(10, 10))
book <- deal_book(list(late))
stopifnot(near_abs(book_cashflows(book, discount = curve)$npv, book_cashflows(book, 0.05)$npv, 1e-11))
keyed <- predictive_distribution(rbind(c(0.75, 1, 0.9), c(0.5, 1, 0.8)),
                                 data.frame(month = c(2L, 0L, 1L)))
stopifnot(near_abs(book_cashflows(book, deflators = keyed)$npv, c(0, -2), 1e-11))
expect_error_like(book_cashflows(book, 0.05, deflators = keyed), "choose one")
expect_error_like(book_cashflows(book, deflators = matrix(1, 1, 3)), "paths")
expect_error_like(book_cashflows(book, deflators = matrix(1, 2, 2)), "month 2")
