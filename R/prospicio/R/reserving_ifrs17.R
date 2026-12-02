#' @include reserving.R reserving_discount.R
NULL

# IFRS 17 measurement of a group of contracts (reserving-ifrs17-measurement.md,
# PR 5): the R half of Python's Ifrs17Group, PaaGroup and ReinsuranceHeld.
# Each group holds its state in Rust: roll_forward() changes it in place
# and ifrs17_to_json() saves it as the same versioned JSON Python writes.

ifrs17_cash <- function(x, what) {
  if (is.null(x)) return(list())
  if (!is.list(x) || (length(x) > 0 && is.null(names(x)))) {
    stop(sprintf("%s must be a named list", what), call. = FALSE)
  }
  x <- as.list(x)
  for (k in names(x)) {
    if (is.numeric(x[[k]]) || is.logical(x[[k]])) x[[k]] <- as.double(x[[k]])
    else if (is.factor(x[[k]])) x[[k]] <- as.character(x[[k]])
  }
  x
}

ifrs17_curve <- function(curve, what = "curve") {
  if (is.null(curve)) return(NULL)
  if (!S7::S7_inherits(curve, discount_curve)) {
    stop(sprintf("%s must be a discount_curve()", what), call. = FALSE)
  }
  list(maturities = curve@maturities, rates = curve@rates)
}

ifrs17_num <- function(x) if (is.null(x)) NaN else as.double(x)

ifrs17_vec <- function(x) if (is.null(x)) numeric(0) else as.double(x)

ifrs17_frame <- function(cols) as.data.frame(cols, stringsAsFactors = FALSE)

ifrs17_period <- function(p) {
  for (k in c("by_component", "by_coverage")) {
    if (!is.null(p[[k]])) p[[k]] <- ifrs17_frame(p[[k]])
  }
  p
}

#' An IFRS 17 group of insurance contracts (general model)
#'
#' A group of insurance contracts under IFRS 17's general measurement
#' model, recognised from its expected cash flows and rolled forward a
#' period at a time (`docs/design/reserving-ifrs17-measurement.md`): the
#' present value of future cash flows, the risk adjustment (RA), the
#' contractual service margin (CSM) and the loss component.
#'
#' The group holds its state: [roll_forward()] changes it in place (a copy
#' of the R object is the same group), and [ifrs17_to_json()] saves it to
#' roll forward next period, in the format Python's `Ifrs17Group.to_json()`
#' writes (`risk_rs.ifrs17_group`). `saveRDS()` does not keep the state;
#' save the JSON instead.
#'
#' @param expected The expected cash flows by future period, the next
#'   first: a named list of numeric vectors `premiums`, `claims`,
#'   `expenses`, `acquisition` and `investment_component` (absent ones
#'   nil), and optionally `premium_timing`, `claim_timing` and
#'   `acquisition_timing` (`"start"`, `"mid"` or `"end"`; premiums and
#'   acquisition at the start and claims at the end by default).
#' @param risk_adjustment The RA at recognition.
#' @param curve The locked-in [discount_curve()].
#' @param coverage_units One per period of coverage; equal when `NULL`.
#' @param discount_coverage_units Discount the coverage units.
#' @param period_years The length of a period in years.
#' @param oci Disaggregate insurance finance income or expense: profit or
#'   loss takes it at the `allocation`'s rates, other comprehensive income
#'   the rest.
#' @param accretion_curve The curve the CSM accretes at, when it differs.
#' @param allocation How profit or loss takes the finance expense under
#'   `oci`: `"locked_in"` (B131), or for cash flows that vary with
#'   financial risk `"effective_yield"` (B132(a)(i)) or
#'   `"projected_crediting"` (B132(a)(ii)); see the Rust reference of
#'   `FinanceAllocation`.
#' @param crediting_rates For `"projected_crediting"`: the crediting rates
#'   expected at recognition, one per period, as fractions.
#' @param ptr Internal.
#' @returns An `ifrs17_group`, with properties `balances` (a list:
#'   `present_value`, `present_value_locked_in`, `present_value_allocated`,
#'   `risk_adjustment`, `csm`, `loss_component`, `liability` and
#'   `accumulated_oci`), `period` (the periods rolled forward) and
#'   `allocation_rates` (the rates per period at which profit or loss
#'   accretes the present value under an effective yield or projected
#'   crediting, the next first; empty under `"locked_in"`) and
#'   `locked_in_curve` (the [discount_curve()] at recognition, or the
#'   weighted average after [ifrs17_add_contracts()]).
#' @seealso [roll_forward()], [as_expected()], [ifrs17_to_json()],
#'   [paa_group()], [reinsurance_held()].
#' @export
#' @examples
#' # IFRS 17 Example 1A: premium 900 at once, claims of 200 a year, RA 120.
#' g <- ifrs17_group(list(premiums = c(900, 0, 0), claims = rep(200, 3)), 120,
#'                   discount_curve(1, 0.05))
#' round(g@balances$csm)
#' year <- roll_forward(g, as_expected(g), list(claims = rep(200, 2)), 80)
#' round(c(year$closing$csm, year$closing$liability))
#' year$by_component
ifrs17_group <- S7::new_class(
  "ifrs17_group",
  package = "prospicio",
  properties = list(
    ptr = S7::new_S3_class("Ifrs17GroupR"),
    balances = S7::new_property(S7::class_list, getter = function(self) self@ptr$balances()),
    period = S7::new_property(S7::class_double, getter = function(self) self@ptr$period()),
    allocation_rates = S7::new_property(
      S7::class_double,
      getter = function(self) self@ptr$allocation_rates()
    ),
    locked_in_curve = S7::new_property(
      S7::class_any,
      getter = function(self) {
        c <- self@ptr$locked_in_curve()
        discount_curve(c$maturities, c$rates)
      }
    )
  ),
  constructor = function(expected, risk_adjustment, curve, coverage_units = NULL,
                         discount_coverage_units = FALSE, period_years = 1, oci = FALSE,
                         accretion_curve = NULL, allocation = "locked_in",
                         crediting_rates = NULL, ptr = NULL) {
    if (is.null(ptr)) {
      c <- ifrs17_curve(curve)
      if (is.null(c)) stop("curve must be a discount_curve()", call. = FALSE)
      ptr <- reserving_result(Ifrs17GroupR$new(
        ifrs17_cash(expected, "expected"), as.double(risk_adjustment), c$maturities, c$rates,
        ifrs17_vec(coverage_units), isTRUE(discount_coverage_units), as.double(period_years),
        isTRUE(oci), ifrs17_curve(accretion_curve, "accretion_curve"),
        as.character(allocation), ifrs17_vec(crediting_rates)
      ))
    }
    S7::new_object(S7::S7_object(), ptr = ptr)
  }
)

#' Add contracts to an IFRS 17 group within its cohort's year
#'
#' Contracts sold during the cohort's year join an [ifrs17_group()] at the
#' current period end (at recognition before the first period), and the
#' group changes in place. The contracts are measured at their own `curve`
#' (maturities from the period end): a net inflow adds to the CSM, a net
#' outflow to the loss component, both on the next period's
#' `new_contracts` line. The group's locked-in curve becomes the weighted
#' average of its own and `curve`, weighted by the present values of the
#' claims and expenses (B72(b), B73); the change in the locked-in present
#' value is finance income or expense of the next period. See the Rust
#' reference of `Group::add_contracts`.
#'
#' @param x An [ifrs17_group()].
#' @param expected The contracts' expected cash flows from the next
#'   period, as for [ifrs17_group()], with the group's timings.
#' @param risk_adjustment The contracts' RA.
#' @param curve The [discount_curve()] at the contracts' recognition.
#' @param coverage_units The contracts' coverage units by future period,
#'   added to the group's.
#' @returns `x`, invisibly, with the contracts added; its
#'   `locked_in_curve` property is the averaged curve.
#' @export
#' @examples
#' flat <- discount_curve(1, 0)
#' g <- ifrs17_group(list(premiums = c(900, 0), claims = rep(400, 2)), 30, flat,
#'                   coverage_units = c(1, 1))
#' ifrs17_add_contracts(g, list(premiums = c(450, 0), claims = rep(200, 2)), 15, flat,
#'                      c(0.5, 0.5))
#' round(g@balances$csm)
ifrs17_add_contracts <- function(x, expected, risk_adjustment, curve, coverage_units) {
  if (!S7::S7_inherits(x, ifrs17_group)) stop("x must be an ifrs17_group", call. = FALSE)
  c <- ifrs17_curve(curve)
  if (is.null(c)) stop("curve must be a discount_curve()", call. = FALSE)
  reserving_result(x@ptr$add_contracts(
    ifrs17_cash(expected, "expected"), as.double(risk_adjustment), c$maturities, c$rates,
    as.double(coverage_units)
  ))
  invisible(x)
}

#' An IFRS 17 group under the premium allocation approach
#'
#' The liability for remaining coverage (LRC) from premiums less revenue on
#' a pattern, and the liability for incurred claims (LIC) at its fulfilment
#' cash flows. [roll_forward()] changes the group in place;
#' [ifrs17_to_json()] saves it (`risk_rs.ifrs17_paa_group`).
#'
#' @param expected_premiums The premium receipts expected over the coverage.
#' @param acquisition The acquisition cash flows expected.
#' @param revenue_pattern The weights of the revenue by period of coverage.
#' @param expense_acquisition Expense acquisition cash flows when paid
#'   instead of amortising them.
#' @param lic_curve The [discount_curve()] that discounts the LIC;
#'   undiscounted when `NULL`.
#' @param period_years The length of a period in years.
#' @param ptr Internal.
#' @returns A `paa_group`, with property `balances` (a list:
#'   `lrc_excluding_loss_component`, `loss_component`, `lrc`,
#'   `lic_present_value`, `lic_risk_adjustment` and `liability`).
#' @export
#' @examples
#' g <- paa_group(1000, 100, c(1, 1))
#' year <- roll_forward(g, 1000, 100, 300, 200, 100, 10)
#' c(year$insurance_revenue, year$insurance_service_expenses)
paa_group <- S7::new_class(
  "paa_group",
  package = "prospicio",
  properties = list(
    ptr = S7::new_S3_class("PaaGroupR"),
    balances = S7::new_property(S7::class_list, getter = function(self) self@ptr$balances())
  ),
  constructor = function(expected_premiums, acquisition, revenue_pattern,
                         expense_acquisition = FALSE, lic_curve = NULL, period_years = 1,
                         ptr = NULL) {
    if (is.null(ptr)) {
      ptr <- reserving_result(PaaGroupR$new(
        as.double(expected_premiums), as.double(acquisition), as.double(revenue_pattern),
        isTRUE(expense_acquisition), ifrs17_curve(lic_curve, "lic_curve"), as.double(period_years)
      ))
    }
    S7::new_object(S7::S7_object(), ptr = ptr)
  }
)

#' An IFRS 17 group of reinsurance contracts held
#'
#' Reinsurance contracts held, measured as an asset: the CSM a net cost or
#' a net gain, the loss-recovery component on onerous underlying groups,
#' and the reinsurer's non-performance. [roll_forward()] changes it in
#' place; [ifrs17_to_json()] saves it (`risk_rs.ifrs17_reinsurance_held`).
#'
#' @param expected The expected ceded cash flows by future period: a named
#'   list of numeric vectors `premiums` (paid to the reinsurer) and
#'   `recoveries`, and optionally `premium_timing` and `recovery_timing`.
#' @param risk_adjustment The RA for the risk transferred.
#' @param curve The locked-in [discount_curve()].
#' @param underlying A list of the underlying [ifrs17_group()]s, or `NULL`;
#'   a group not yet rolled forward that is onerous gives income at
#'   recognition.
#' @param shares The share of each underlying group's claims recovered.
#' @param coverage_units One per period of coverage; equal when `NULL`.
#' @param period_years The length of a period in years.
#' @param retroactive Expense a net cost at recognition (paragraph 65A).
#' @param default_probability,loss_given_default The reinsurer's annual
#'   probability of default and the share of a recovery lost on default;
#'   no allowance when both are `NULL`.
#' @param ptr Internal.
#' @returns A `reinsurance_held`, with properties `balances` (a list:
#'   `present_value`, `present_value_locked_in`, `non_performance`,
#'   `risk_adjustment`, `csm`, `loss_recovery` and `asset`) and `period`.
#' @export
#' @examples
#' held <- reinsurance_held(list(premiums = c(300, 0, 0), recoveries = rep(90, 3)), 15,
#'                          discount_curve(1, 0))
#' held@balances$csm
#' year <- roll_forward(held, as_expected(held), list(recoveries = rep(90, 2)), 10)
#' c(year$allocation, year$net_expense)
reinsurance_held <- S7::new_class(
  "reinsurance_held",
  package = "prospicio",
  properties = list(
    ptr = S7::new_S3_class("ReinsuranceHeldR"),
    balances = S7::new_property(S7::class_list, getter = function(self) self@ptr$balances()),
    period = S7::new_property(S7::class_double, getter = function(self) self@ptr$period())
  ),
  constructor = function(expected, risk_adjustment, curve, underlying = NULL, shares = NULL,
                         coverage_units = NULL, period_years = 1, retroactive = FALSE,
                         default_probability = NULL, loss_given_default = NULL, ptr = NULL) {
    if (is.null(ptr)) {
      c <- ifrs17_curve(curve)
      if (is.null(c)) stop("curve must be a discount_curve()", call. = FALSE)
      ptr <- reserving_result(ReinsuranceHeldR$new(
        ifrs17_cash(expected, "expected"), as.double(risk_adjustment), c$maturities, c$rates,
        ifrs17_groups(underlying), ifrs17_vec(shares), ifrs17_vec(coverage_units),
        as.double(period_years), isTRUE(retroactive), ifrs17_num(default_probability),
        ifrs17_num(loss_given_default)
      ))
    }
    S7::new_object(S7::S7_object(), ptr = ptr)
  }
)

ifrs17_groups <- function(underlying) {
  if (is.null(underlying)) return(list())
  if (S7::S7_inherits(underlying, ifrs17_group)) underlying <- list(underlying)
  lapply(seq_along(underlying), function(k) {
    g <- underlying[[k]]
    if (!S7::S7_inherits(g, ifrs17_group)) {
      stop(sprintf("underlying group %d is not an ifrs17_group", k), call. = FALSE)
    }
    g@ptr
  })
}

#' Roll an IFRS 17 group forward over one period
#'
#' Measures the group at the period's end and changes it in place: the
#' group's `balances` become the period's `closing`, and its `period` goes
#' up by one.
#'
#' For an [ifrs17_group()], give `actual` (what happened in the period: a
#' named list of `premiums`, `premiums_for_future_service`, `claims`,
#' `expenses`, `acquisition` and `investment_component`, absent ones nil;
#' [as_expected()] gives the period as expected), `expected` (the expected
#' cash flows as at the period end, as for the constructor) and
#' `risk_adjustment` (the RA at the period end). For a [paa_group()], give
#' `premiums_received`, `acquisition_paid`, `claims_incurred`,
#' `claims_paid`, `lic_present_value` and `lic_risk_adjustment`. For a
#' [reinsurance_held()], give `actual` (`premiums`,
#' `premiums_for_future_service` and `recoveries`), `expected` and
#' `risk_adjustment`, and its underlying groups in their order, each
#' already rolled forward over this period.
#'
#' @param x An `ifrs17_group`, `paa_group` or `reinsurance_held`.
#' @param ... The period's inputs, as above, and these options:
#'   * `ifrs17_group`: `risk_adjustment_released` and
#'     `acquisition_recovered` (by coverage units when `NULL`),
#'     `future_coverage_units`, `current_curve` (a [discount_curve()] at
#'     the period end, maturities from then), `financial_revision` (the
#'     opening view revised for financial assumptions, as `expected`) and
#'     `crediting_rates` (for `"projected_crediting"`: the rate credited in
#'     the period, then those expected after it);
#'   * `paa_group`: `expected_premiums` (the premium receipts expected over
#'     the whole coverage, revised) and `remaining_fulfilment` (the general
#'     model's fulfilment cash flows of the remaining coverage, for the
#'     onerous test);
#'   * `reinsurance_held`: `underlying`, `risk_adjustment_released`,
#'     `future_coverage_units`, `current_curve`, `default_probability` and
#'     `loss_given_default` (the reinsurer's risk of non-performance
#'     revised at the period end).
#' @returns A list of the period's profit or loss lines, its
#'   reconciliations as data frames with a `line` column (`by_component`
#'   and, for the insurance groups, `by_coverage`), and `closing` (the
#'   balances). A reinsurance period also has the allocation of premiums
#'   paid and its parts, the amounts recovered and their parts,
#'   `net_expense`, `finance_income` and the `loss_recovery` movement.
#' @export
#' @examples
#' g <- ifrs17_group(list(premiums = c(900, 0, 0), claims = rep(200, 3)), 120,
#'                   discount_curve(1, 0.05))
#' year <- roll_forward(g, as_expected(g), list(claims = rep(200, 2)), 80)
#' year$profit
#' g@period
roll_forward <- S7::new_generic("roll_forward", "x", function(x, ...) S7::S7_dispatch())

S7::method(roll_forward, ifrs17_group) <- function(x, actual, expected, risk_adjustment,
                                                   risk_adjustment_released = NULL,
                                                   acquisition_recovered = NULL,
                                                   future_coverage_units = NULL,
                                                   current_curve = NULL,
                                                   financial_revision = NULL,
                                                   crediting_rates = NULL, ...) {
  revision <- if (is.null(financial_revision)) NULL else
    ifrs17_cash(financial_revision, "financial_revision")
  ifrs17_period(reserving_result(x@ptr$roll_forward(
    ifrs17_cash(actual, "actual"), ifrs17_cash(expected, "expected"), as.double(risk_adjustment),
    ifrs17_num(risk_adjustment_released), ifrs17_num(acquisition_recovered),
    ifrs17_vec(future_coverage_units), ifrs17_curve(current_curve, "current_curve"), revision,
    ifrs17_vec(crediting_rates)
  ), S7::S7_generic_call()))
}

S7::method(roll_forward, paa_group) <- function(x, premiums_received, acquisition_paid,
                                                claims_incurred, claims_paid,
                                                lic_present_value, lic_risk_adjustment,
                                                expected_premiums = NULL,
                                                remaining_fulfilment = NULL, ...) {
  ifrs17_period(reserving_result(x@ptr$roll_forward(
    as.double(premiums_received), as.double(acquisition_paid), as.double(claims_incurred),
    as.double(claims_paid), as.double(lic_present_value), as.double(lic_risk_adjustment),
    ifrs17_num(expected_premiums), ifrs17_num(remaining_fulfilment)
  ), S7::S7_generic_call()))
}

S7::method(roll_forward, reinsurance_held) <- function(x, actual, expected, risk_adjustment,
                                                       underlying = NULL,
                                                       risk_adjustment_released = NULL,
                                                       future_coverage_units = NULL,
                                                       current_curve = NULL,
                                                       default_probability = NULL,
                                                       loss_given_default = NULL, ...) {
  ifrs17_period(reserving_result(x@ptr$roll_forward(
    ifrs17_cash(actual, "actual"), ifrs17_cash(expected, "expected"), as.double(risk_adjustment),
    ifrs17_groups(underlying), ifrs17_num(risk_adjustment_released),
    ifrs17_vec(future_coverage_units), ifrs17_curve(current_curve, "current_curve"),
    ifrs17_num(default_probability), ifrs17_num(loss_given_default)
  ), S7::S7_generic_call()))
}

#' The next period's cash flows as expected
#'
#' For [roll_forward()]'s `actual`, when the period goes as expected.
#'
#' @param x An [ifrs17_group()] or [reinsurance_held()].
#' @param ... Unused; for methods.
#' @returns A named list of the period's cash flows.
#' @export
#' @examples
#' g <- ifrs17_group(list(premiums = c(900, 0), claims = rep(400, 2)), 30,
#'                   discount_curve(1, 0))
#' as_expected(g)
as_expected <- S7::new_generic("as_expected", "x", function(x, ...) S7::S7_dispatch())

S7::method(as_expected, ifrs17_group) <- function(x, ...) x@ptr$as_expected()
S7::method(as_expected, reinsurance_held) <- function(x, ...) x@ptr$as_expected()

#' Save and restore an IFRS 17 group
#'
#' `ifrs17_to_json()` writes a group's state as the versioned JSON Python's
#' `to_json()` writes (`risk_rs.ifrs17_group`, `risk_rs.ifrs17_paa_group`
#' or `risk_rs.ifrs17_reinsurance_held`, format 1), and
#' `ifrs17_from_json()` reads one back, choosing the class from its format,
#' so a group rolled forward this quarter rolls forward next quarter to the
#' same numbers, from R or Python.
#'
#' @param x An [ifrs17_group()], [paa_group()] or [reinsurance_held()].
#' @param text A JSON document from `ifrs17_to_json()` or Python.
#' @returns `ifrs17_to_json()`: a string. `ifrs17_from_json()`: the group.
#' @export
#' @examples
#' g <- ifrs17_group(list(premiums = c(900, 0), claims = rep(400, 2)), 30,
#'                   discount_curve(1, 0))
#' copy <- ifrs17_from_json(ifrs17_to_json(g))
#' identical(copy@balances, g@balances)
ifrs17_to_json <- function(x) {
  if (S7::S7_inherits(x, ifrs17_group) || S7::S7_inherits(x, paa_group) ||
      S7::S7_inherits(x, reinsurance_held)) {
    return(x@ptr$to_json())
  }
  stop("x must be an ifrs17_group, paa_group or reinsurance_held", call. = FALSE)
}

#' @rdname ifrs17_to_json
#' @export
ifrs17_from_json <- function(text) {
  text <- paste(as.character(text), collapse = "\n")
  format <- regmatches(text, regexpr('"format"\\s*:\\s*"[^"]*"', text))
  format <- if (length(format)) sub('.*"([^"]*)"$', "\\1", format) else ""
  switch(format,
    risk_rs.ifrs17_group = ifrs17_group(ptr = reserving_result(Ifrs17GroupR$from_json(text))),
    risk_rs.ifrs17_paa_group = paa_group(ptr = reserving_result(PaaGroupR$from_json(text))),
    risk_rs.ifrs17_reinsurance_held =
      reinsurance_held(ptr = reserving_result(ReinsuranceHeldR$from_json(text))),
    stop(sprintf(paste0("text is not an IFRS 17 group's JSON: its format is %s, not ",
                        "risk_rs.ifrs17_group, risk_rs.ifrs17_paa_group or ",
                        "risk_rs.ifrs17_reinsurance_held"),
                 if (nzchar(format)) dQuote(format, FALSE) else "missing"), call. = FALSE)
  )
}
