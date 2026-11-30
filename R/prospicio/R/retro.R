#' Insurance charge and savings (Table M, Table L)
#'
#' For aggregate losses `A` with mean `E` and an entry ratio `r` (losses as
#' a multiple of their expectation), the insurance charge is
#' `phi(r) = E[max(A / E - r, 0)]` and the insurance savings
#' `psi(r) = E[max(r - A / E, 0)]`, with `phi(r) - psi(r) = 1 - r`. These
#' are the two columns of a Table M.
#'
#' With a per-occurrence limit, pass the limited aggregate. Left alone it
#' gives the limited Table M, with entry ratios on the limited expected
#' loss. With `unlimited_expected` it gives a Table L: entry ratios on the
#' unlimited expected loss, and the share of losses the limit removes,
#' `k = (E - E*) / E`, added to the charge, so that `phi - psi = 1 - r`
#' still.
#'
#' @param aggregate The aggregate losses: a [grid_distribution] (from
#'   [compound_distribution()] or [compound_auto()]), or a numeric vector
#'   of simulated or observed totals, each equally likely.
#' @param entry_ratios Entry ratios at which to evaluate.
#' @param unlimited_expected For a Table L, the expected aggregate loss
#'   without the per-occurrence limit; `NULL` otherwise.
#' @returns A data frame with columns `entry_ratio`, `charge` and
#'   `savings`, and attributes `expected` (what the entry ratios multiply)
#'   and `loss_elimination` (`k`; 0 unless a Table L).
#' @export
#' @examples
#' # Four equally likely years.
#' insurance_charge(c(0, 50, 100, 250), c(0, 0.5, 1, 2))
#'
#' # A compound Poisson on a grid.
#' sev <- discretize(gamma_from_mean_cv(10, 1), step = 0.25, points = 2^10)
#' agg <- compound_distribution(poisson_count(4), sev, 2^12, method = "fft")
#' insurance_charge(agg, c(0.5, 1, 1.5))
#'
#' # Table L: the same years with each occurrence limited, unlimited mean 132.5.
#' tl <- insurance_charge(c(110, 100, 0, 200), c(0, 1), unlimited_expected = 132.5)
#' attr(tl, "loss_elimination")
insurance_charge <- function(aggregate, entry_ratios, unlimited_expected = NULL) {
  r <- rust_result(insurance_charge_rust(retro_aggregate(aggregate), as.double(entry_ratios),
                                         null_nan(unlimited_expected)))
  out <- data.frame(entry_ratio = r$entry_ratio, charge = r$charge, savings = r$savings)
  attr(out, "expected") <- r$expected
  attr(out, "loss_elimination") <- r$loss_elimination
  out
}

# A grid's pointer, or the totals as doubles.
retro_aggregate <- function(aggregate) {
  if (is.numeric(aggregate)) as.double(aggregate) else aggregate@ptr
}

#' Retrospective rating plan
#'
#' A retrospective premium is `T * (b + c * L)` for a year's losses `L`,
#' no less than a minimum `H` and no more than a maximum `G`, with `T` the
#' tax multiplier, `c` the loss conversion factor and `b` the basic
#' premium. `retro_balance()` finds the basic premium at which the plan
#' collects the guaranteed-cost premium `T * (e + E)` on average, from the
#' insurance charge at the entry ratios where the minimum and the maximum
#' bind. [retro_premium()] gives the premium for given losses, with the tax
#' multiplier folded into its `basic` and `lcm`:
#' `retro_premium(losses, basic = T * b, lcm = T * c, minimum = H, maximum = G)`.
#'
#' A plan with a loss limit takes the losses with each occurrence limited:
#' pass the limited aggregate and `unlimited_expected`, so that the plan
#' balances against a Table L. Its basic premium then carries the cost of
#' the limit.
#'
#' A minimum high enough that the plan would balance only with a negative
#' basic premium is refused, as are a minimum at or above the
#' guaranteed-cost premium and a maximum at or below it.
#'
#' @param aggregate The plan's aggregate losses, as in
#'   [insurance_charge()].
#' @param expected_loss The expected losses `E`, without any loss limit.
#' @param expense Expenses and profit `e`, excluding the premium tax.
#' @param loss_conversion The loss conversion factor `c`.
#' @param tax_multiplier The tax multiplier `T`.
#' @param minimum,maximum The minimum and maximum premium; `Inf` for no
#'   maximum.
#' @param unlimited_expected With a loss limit, the expected aggregate loss
#'   without it (normally `expected_loss`); `NULL` otherwise.
#' @returns A list with `basic`, `entry_ratio_minimum`
#'   and `entry_ratio_maximum` (where the minimum and the maximum bind; the
#'   first is negative when the minimum never binds),
#'   `net_insurance_charge` and `expected_premium`.
#' @seealso [insurance_charge()] for the table, [retro_premium()] for the
#'   premium of given losses.
#' @export
#' @examples
#' losses <- c(0, 10, 30, 50, 70, 90, 120, 150, 200, 280)
#' b <- retro_balance(losses, expected_loss = 100, expense = 30, loss_conversion = 1.1,
#'                    tax_multiplier = 1.03, minimum = 80, maximum = 220)
#' b$basic
#' # The plan collects the guaranteed-cost premium on average.
#' mean(retro_premium(losses, basic = 1.03 * b$basic, lcm = 1.03 * 1.1, minimum = 80, maximum = 220))
#' b$expected_premium
retro_balance <- function(aggregate, expected_loss, expense, loss_conversion = 1,
                          tax_multiplier = 1, minimum = 0, maximum = Inf,
                          unlimited_expected = NULL) {
  rust_result(retro_balance_rust(retro_aggregate(aggregate), null_nan(unlimited_expected),
                                 as.double(expected_loss), as.double(expense),
                                 as.double(loss_conversion), as.double(tax_multiplier),
                                 as.double(minimum), as.double(maximum)))
}

#' Large deductible plan
#'
#' A large deductible policy has the insured reimburse the insurer for each
#' occurrence's losses up to a per-occurrence deductible, and for no more
#' than an aggregate limit `M` in the year; the insurer keeps the rest.
#' The premium is balanced as a retrospective plan is: a guaranteed-cost
#' policy would charge `T * (e + E)`. Under the deductible the insured
#' instead pays the premium `P` and is billed `c * R` for its expected
#' reimbursements `R`, and the premium makes up the rest,
#' `P = T * (e + E - (1 - u) * c * R)`, with `u` the share of the bill the
#' insurer expects not to collect. The tax multiplier applies to the premium
#' only, not to the reimbursements.
#'
#' With a per-occurrence deductible, pass the losses held to it as
#' `aggregate`, with `unlimited_expected` (the expected aggregate loss
#' without the deductible, normally `expected_loss`), so that the plan reads
#' a Table L. With no per-occurrence deductible, pass the whole aggregate
#' and leave `unlimited_expected` as `NULL`. A limited table that is not a
#' Table L is refused.
#'
#' @param aggregate The aggregate losses, as in [insurance_charge()].
#' @param expected_loss The unlimited expected losses `E`.
#' @param aggregate_limit The aggregate limit `M` on the reimbursements;
#'   `Inf` for none.
#' @param expense Expenses and profit `e`.
#' @param loss_conversion The loss conversion factor `c` on the
#'   reimbursements.
#' @param tax_multiplier The tax multiplier `T`.
#' @param uncollectible The share `u` of the billed reimbursements the
#'   insurer expects not to collect, in `[0, 1]`.
#' @param unlimited_expected For a per-occurrence deductible, the expected
#'   aggregate loss without it; `NULL` otherwise.
#' @returns A list with `entry_ratio` (`M / E`), `per_occurrence_excess` and
#'   `aggregate_excess` (the insurer's expected losses above the deductible
#'   and above the aggregate limit), `insurer_loss` (their sum),
#'   `reimbursement` (`R`), `billed` (`c * R`), `uncollectible` (`u * c * R`),
#'   `premium` (`P`), `insured_cost` (`P + c * R`) and `guaranteed_cost`
#'   (`T * (e + E)`).
#' @seealso [insurance_charge()], [retro_balance()], [dividend_evaluate()]
#' @export
#' @examples
#' losses <- c(0, 10, 30, 50, 70, 90, 120, 150, 200, 280)
#' # An aggregate limit of 0 is the guaranteed-cost premium.
#' deductible_quote(losses, expected_loss = 100, aggregate_limit = 0, expense = 30)$premium
#' deductible_quote(losses, expected_loss = 100, aggregate_limit = 120, expense = 30,
#'                  loss_conversion = 1.1)
deductible_quote <- function(aggregate, expected_loss, aggregate_limit, expense,
                             loss_conversion = 1, tax_multiplier = 1, uncollectible = 0,
                             unlimited_expected = NULL) {
  rust_result(deductible_quote_rust(
    retro_aggregate(aggregate), null_nan(unlimited_expected), as.double(expected_loss),
    as.double(aggregate_limit), as.double(expense), as.double(loss_conversion),
    as.double(tax_multiplier), as.double(uncollectible)
  ))
}

#' Participating dividend plan
#'
#' A participating policy has the premium `P` paid up front, and at
#' expiration the insurer returns a dividend
#' `D(L) = f * P + min(D_max, s * max(L_0 - L, 0))` that grows as the
#' year's losses `L` fall below a threshold `L_0`: `f` is the flat dividend
#' (a share of the premium, paid whatever the losses), `s` the share of the
#' shortfall returned and `D_max` the most the sliding part returns.
#'
#' `dividend_evaluate()` gives the expected dividend at a threshold, from
#' the savings of the losses' table. `dividend_balance()` finds the
#' threshold at which the expected net premium `P - E[D]` is `net_premium`,
#' for example the guaranteed-cost premium the plan must still collect; it
#' is refused for a target above the premium less the flat dividend, and
#' for one below the premium less the flat dividend and the cap (a bounded
#' loss distribution can reach the cap exactly). `dividend_paid()` is the
#' dividend `D(L)` for given losses.
#'
#' @param aggregate The losses the dividend reads, as in
#'   [insurance_charge()].
#' @param premium The premium `P`.
#' @param share The share `s` of the shortfall returned, above 0 and at
#'   most 1.
#' @param flat The flat dividend `f` as a share of the premium, in `[0, 1)`.
#' @param maximum The cap `D_max` on the sliding dividend; `Inf` for none.
#' @param threshold The threshold loss `L_0`, non-negative.
#' @param net_premium The expected net premium to balance to.
#' @param loss Losses at which to take the dividend. `dividend_paid()`
#'   refuses a loss or a threshold that is `NA` or not finite.
#' @param unlimited_expected For losses held to a per-occurrence limit, the
#'   expected aggregate loss without it (a Table L); `NULL` otherwise.
#' @returns `dividend_evaluate()` and `dividend_balance()`: a list with
#'   `threshold`, `entry_ratio` (`L_0 / E`), `entry_ratio_cap` (where the
#'   cap binds; 0 when it never does), `expected_dividend`, `net_premium` and
#'   `dividend_ratio` (`E[D] / P`). `dividend_paid()`: a numeric vector, one
#'   value a loss.
#' @seealso [insurance_charge()], [deductible_quote()]
#' @export
#' @examples
#' # Four equally likely years; half the shortfall below 60 returned.
#' years <- c(0, 40, 80, 120)
#' dividend_evaluate(years, premium = 100, share = 0.5, threshold = 60)
#' # The threshold that leaves a net premium of 90.
#' dividend_balance(years, premium = 100, share = 0.5, net_premium = 90)$threshold
#' dividend_paid(100, 0.5, threshold = 60, loss = years)
dividend_evaluate <- function(aggregate, premium, share, threshold, flat = 0, maximum = Inf,
                              unlimited_expected = NULL) {
  rust_result(dividend_evaluate_rust(
    retro_aggregate(aggregate), null_nan(unlimited_expected), as.double(premium),
    as.double(share), as.double(flat), as.double(maximum), as.double(threshold)
  ))
}

#' @rdname dividend_evaluate
#' @export
dividend_balance <- function(aggregate, premium, share, net_premium, flat = 0, maximum = Inf,
                             unlimited_expected = NULL) {
  rust_result(dividend_balance_rust(
    retro_aggregate(aggregate), null_nan(unlimited_expected), as.double(premium),
    as.double(share), as.double(flat), as.double(maximum), as.double(net_premium)
  ))
}

#' @rdname dividend_evaluate
#' @export
dividend_paid <- function(premium, share, threshold, loss, flat = 0, maximum = Inf) {
  if (!is.numeric(threshold) || length(threshold) != 1 || !is.finite(threshold)) {
    stop("threshold must be finite, a number and not NA", call. = FALSE)
  }
  rust_result(dividend_paid_rust(
    as.double(premium), as.double(share), as.double(flat), as.double(maximum),
    as.double(threshold), as.double(loss)
  ))
}
