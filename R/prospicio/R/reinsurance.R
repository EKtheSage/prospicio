# Aggregate lane: reinsurance layers and towers, over
# crates/prospicio-r/src/reinsurance.rs. The #' comments are the package
# documentation (see distributions.R).

#' @include aggregate.R
NULL

#' Excess-of-loss reinsurance layer
#'
#' `limit` xs `attachment` on each loss, then annual terms. For one year,
#' `ceded = share * min(max(sum of per-loss recoveries - aggregate_deductible,
#' 0), aggregate_limit)`, less any loss corridor ([with_loss_corridor()])
#' before the annual limit.
#'
#' @param name Layer name, unique within a tower.
#' @param limit Per-occurrence limit; may be `Inf`.
#' @param attachment Per-occurrence attachment.
#' @param share Placed share, in `(0, 1]`.
#' @param aggregate_deductible Annual aggregate deductible.
#' @param aggregate_limit Annual aggregate limit; `Inf` for none.
#' @param reinstatements Number of free reinstatements, which sets the annual
#'   limit to `limit * (reinstatements + 1)`; cannot be combined with a finite
#'   `aggregate_limit`.
#' @param premium Upfront premium for the placed share: the base of paid
#'   reinstatements, ceding and profit commissions and a sliding scale's loss
#'   ratio. [with_rate_on_line()] and its siblings set it from a quote.
#' @param reinstatement_rates Paid reinstatements: one rate per reinstatement,
#'   as a fraction of `premium` (1 is 100%), pro rata as to amount. Sets the
#'   annual limit to `limit * (length(reinstatement_rates) + 1)`; cannot be
#'   combined with `reinstatements` or a finite `aggregate_limit`.
#' @param pro_rata_time Paid reinstatements also pro rata as to time: the
#'   limit a loss at time `t` (the fraction of the year elapsed) uses up is
#'   charged at `1 - t`. Needs `reinstatement_rates`, and events with times
#'   ([with_uniform_times()], or `times` in [events_from_years()]).
#' @param allocation How the annual terms (aggregate deductible and limit,
#'   reinstatements) split the year's recovery among its events:
#'   `"event_order"` uses the aggregate limit up in the order the events
#'   occur, so a later event gets what is left; `"pro_rata"` scales every
#'   event's recovery by the same factor, the annual recovery after the terms
#'   over the one before them. The annual total is the same; the split by
#'   event, and so what an inuring stage sees, differs. Cannot be combined
#'   with `pro_rata_time`.
#' @param ptr Internal: an existing layer to wrap.
#' @returns An `xol_layer` object with read-only properties for each term
#'   (`loss_corridor` is `c(lower, upper, retained)`, `ceding_commission` the
#'   flat rate, `sliding_scale` a data frame of `commission` and `loss_ratio`
#'   (or `NULL`), `profit_commission` `c(share, allowance)`,
#'   `no_claims_bonus` `c(share, years, threshold)` ([with_no_claims_bonus()]) and
#'   `swing_rating` `c(basic, lcm, minimum, maximum)`; `profit_commission_carry`
#'   `list(years)` and `sliding_scale_carry` `list(deficit, credit, years)`
#'   (`NULL` when nothing is carried, `years` `NULL` without limit); each empty when there
#'   is none; `brokerage` the flat rate, `brokerage_scale` a data frame of
#'   `rate` and `loss_ratio`, `deductions` a data frame of `label`, `basis`,
#'   `value` and `inside_nmbf` (or `NULL`), and the flags
#'   `scales_before_annual_terms` and `brokerage_within_commission_range`;
#'   see [with_brokerage()]), and `sees_aggregate_part`, whether the layer cedes from an
#'   event set's aggregate part ([with_aggregate_part()]: on the loss with
#'   attachment 0 and no limit, a quota share or a stop loss), and
#'   `franchise`, `disappearing` (the end of a disappearing deductible, `NA`
#'   without one), `nth_event` and `drop_down` ([with_franchise()]).
#' @seealso [quota_share()] and [aggregate_stop_loss()] for the other contract
#'   types, which are layers too; [with_loss_corridor()] for a corridor;
#'   [with_rate_on_line()], [with_ceding_commission()] and
#'   [with_swing_rating()] for premiums and commissions.
#' @export
#' @examples
#' l <- xol_layer("5x5", 5e6, 5e6, reinstatements = 1)
#' ceded(l, 7e6)
#' ceded(l, c(12e6, 20e6, 30e6))
#' paid <- xol_layer("10x10", 10, 10, premium = 2, reinstatement_rates = c(1, 0.5))
#' reinstatement_premium(paid, c(22, 12))
#' timed <- xol_layer("10x10", 10, 10, premium = 2, reinstatement_rates = c(1, 0.5),
#'                    pro_rata_time = TRUE)
#' reinstatement_premium(timed, c(22, 12), times = c(0.25, 0.5))
#' ceded_by_event(xol_layer("10x5", 10, 5, reinstatements = 1), c(15, 20, 10))
#' ceded_by_event(xol_layer("10x5", 10, 5, reinstatements = 1, allocation = "pro_rata"),
#'                c(15, 20, 10))
xol_layer <- S7::new_class(
  "xol_layer",
  package = "prospicio",
  properties = list(
    ptr = S7::new_S3_class("XolLayer"),
    name = S7::new_property(S7::class_character, getter = function(self) self@ptr$name()),
    limit = S7::new_property(S7::class_double, getter = function(self) self@ptr$limit()),
    attachment = S7::new_property(S7::class_double, getter = function(self) self@ptr$attachment()),
    share = S7::new_property(S7::class_double, getter = function(self) self@ptr$share()),
    aggregate_deductible = S7::new_property(
      S7::class_double, getter = function(self) self@ptr$aggregate_deductible()
    ),
    aggregate_limit = S7::new_property(S7::class_double, getter = function(self) self@ptr$aggregate_limit()),
    premium = S7::new_property(S7::class_double, getter = function(self) self@ptr$premium()),
    reinstatement_rates = S7::new_property(
      S7::class_double, getter = function(self) self@ptr$reinstatement_rates()
    ),
    pro_rata_time = S7::new_property(S7::class_logical, getter = function(self) self@ptr$pro_rata_time()),
    sees_aggregate_part = S7::new_property(
      S7::class_logical, getter = function(self) self@ptr$sees_aggregate_part()
    ),
    allocation = S7::new_property(S7::class_character, getter = function(self) self@ptr$allocation()),
    scope = S7::new_property(S7::class_any, getter = function(self) self@ptr$scope()),
    franchise = S7::new_property(S7::class_logical, getter = function(self) self@ptr$franchise()),
    disappearing = S7::new_property(S7::class_double, getter = function(self) self@ptr$disappearing()),
    nth_event = S7::new_property(S7::class_double, getter = function(self) {
      p <- self@ptr$nth_event()
      if (length(p)) stats::setNames(p, c("n", "threshold")) else p
    }),
    drop_down = S7::new_property(S7::class_any, getter = function(self) self@ptr$drop_down()),
    loss_corridor = S7::new_property(S7::class_double, getter = function(self) self@ptr$loss_corridor()),
    ceding_commission = S7::new_property(
      S7::class_double, getter = function(self) self@ptr$ceding_commission()
    ),
    sliding_scale = S7::new_property(S7::class_any, getter = function(self) {
      a <- self@ptr$sliding_scale()
      if (!length(a)) return(NULL)
      n <- length(a) / 2
      data.frame(commission = a[seq_len(n)], loss_ratio = a[n + seq_len(n)])
    }),
    profit_commission = S7::new_property(S7::class_double, getter = function(self) {
      p <- self@ptr$profit_commission()
      if (length(p)) stats::setNames(p, c("share", "allowance")) else p
    }),
    no_claims_bonus = S7::new_property(S7::class_double, getter = function(self) {
      p <- self@ptr$no_claims_bonus()
      if (length(p)) stats::setNames(p, c("share", "years", "threshold")) else p
    }),
    swing_rating = S7::new_property(S7::class_double, getter = function(self) {
      p <- self@ptr$swing_rating()
      if (length(p)) stats::setNames(p, c("basic", "lcm", "minimum", "maximum")) else p
    }),
    profit_commission_carry = S7::new_property(S7::class_any, getter = function(self) {
      p <- self@ptr$profit_commission_carry()
      if (!length(p)) return(NULL)
      list(years = if (is.nan(p[[1]])) NULL else p[[1]])
    }),
    sliding_scale_carry = S7::new_property(S7::class_any, getter = function(self) {
      p <- self@ptr$sliding_scale_carry()
      if (!length(p)) return(NULL)
      list(deficit = p[[1]] == 1, credit = p[[2]] == 1,
           years = if (is.nan(p[[3]])) NULL else p[[3]])
    }),
    brokerage = S7::new_property(S7::class_double, getter = function(self) self@ptr$brokerage()),
    brokerage_scale = S7::new_property(S7::class_any, getter = function(self) {
      a <- self@ptr$brokerage_scale()
      if (!length(a)) return(NULL)
      n <- length(a) / 2
      data.frame(rate = a[seq_len(n)], loss_ratio = a[n + seq_len(n)])
    }),
    deductions = S7::new_property(S7::class_any, getter = function(self) {
      d <- self@ptr$deductions()
      if (!length(d$label)) return(NULL)
      data.frame(label = d$label, basis = d$basis, value = d$value,
                 inside_nmbf = d$inside_nmbf)
    }),
    scales_before_annual_terms = S7::new_property(
      S7::class_logical, getter = function(self) self@ptr$scales_before_annual_terms()
    ),
    brokerage_within_commission_range = S7::new_property(
      S7::class_logical, getter = function(self) self@ptr$brokerage_within_commission_range()
    )
  ),
  constructor = function(name, limit, attachment, share = 1, aggregate_deductible = 0,
                         aggregate_limit = Inf, reinstatements = NULL, premium = 0,
                         reinstatement_rates = NULL, pro_rata_time = FALSE,
                         allocation = "event_order", ptr = NULL) {
    if (is.null(ptr)) {
      reinst <- if (is.null(reinstatements)) -1 else as.double(reinstatements)
      ptr <- rust_result(XolLayer$new(
        as.character(name), as.double(limit), as.double(attachment), as.double(share),
        as.double(aggregate_deductible), as.double(aggregate_limit), reinst,
        as.double(premium), as.double(reinstatement_rates), !is.null(reinstatement_rates),
        isTRUE(pro_rata_time), as.character(allocation)
      ))
    }
    S7::new_object(S7::S7_object(), ptr = ptr)
  }
)

#' Loss corridor
#'
#' The same layer with a loss corridor: of the annual layer loss at 100%
#' after the annual deductible, the cedant keeps `retained` of the part
#' between `lower` and `upper`; the annual limit then caps what is left, so
#' the reinsurer still pays up to the full annual limit. Reinstatement
#' premiums follow the loss after the corridor. A corridor quoted as loss
#' ratios `lr` on the reinsurer's premium `P` for a placed share `s` is
#' `lr * P / s` (for a quota share, `P / s` is the subject premium).
#'
#' @param layer An [xol_layer] (any contract type).
#' @param lower Lower bound; non-negative.
#' @param upper Upper bound; finite, above `lower`.
#' @param retained Share of the band the cedant keeps, in `(0, 1]`.
#' @returns An [xol_layer].
#' @export
#' @examples
#' # A 30% quota share; the cedant keeps the loss ratio between 70% and 90%
#' # of a subject premium of 100.
#' qs <- with_loss_corridor(quota_share("QS", 0.3), 70, 90)
#' ceded(qs, c(50, 30))
#' ceded(qs, 120)
with_loss_corridor <- function(layer, lower, upper, retained = 1) {
  xol_layer(ptr = rust_result(layer@ptr$with_loss_corridor(
    as.double(lower), as.double(upper), as.double(retained)
  )))
}

#' Layer premium from a quote
#'
#' The same layer with its premium for the placed share set from a quote at
#' 100% of the layer: a rate on line (`share * rol * limit`; needs a finite
#' limit), a rate on the subject premium (`share * rate * subject_premium`;
#' a quota share's ceded premium is a rate of 1), or a deposit amount
#' (`share * amount`). Set the share first. The premium is the base of
#' paid reinstatements, commissions and a sliding scale's loss ratio.
#'
#' @param layer An [xol_layer] (any contract type).
#' @param rol Rate on line.
#' @param rate Rate on the subject premium.
#' @param subject_premium The subject (underlying) premium.
#' @param amount Deposit premium at 100% of the layer.
#' @returns An [xol_layer].
#' @export
#' @examples
#' with_rate_on_line(xol_layer("10x10", 10e6, 10e6), 0.125)@premium
#' with_premium_rate(quota_share("QS", 0.3), 1, 1000)@premium
#' with_deposit_premium(xol_layer("5x5", 5e6, 5e6, share = 0.4), 1e6)@premium
with_rate_on_line <- function(layer, rol) {
  xol_layer(ptr = rust_result(layer@ptr$with_rate_on_line(as.double(rol))))
}

#' @rdname with_rate_on_line
#' @export
with_premium_rate <- function(layer, rate, subject_premium) {
  xol_layer(ptr = rust_result(layer@ptr$with_premium_rate(as.double(rate), as.double(subject_premium))))
}

#' @rdname with_rate_on_line
#' @export
with_deposit_premium <- function(layer, amount) {
  xol_layer(ptr = rust_result(layer@ptr$with_deposit_premium(as.double(amount))))
}

#' Ceding and profit commissions
#'
#' The same layer with a commission paid back to the cedant, figured on the
#' year's premium and ceded loss:
#'
#' - `with_ceding_commission()`: a flat `rate` of the year's premium (the
#'   swing-rated premium, if any; reinstatement premiums carry none).
#' - `with_sliding_scale()`: the commission rate at the year's ceded loss
#'   ratio (ceded loss over premium), linear between the anchors
#'   `(commission, loss_ratio)` and flat beyond the first and last, as
#'   `aggregate`'s `slide`. It replaces a flat commission.
#' - `with_profit_commission()`: `share * max(premium * (1 - allowance) -
#'   ceded, 0)`, as `aggregate`'s `pc <share> after <allowance>`; the
#'   allowance includes any ceding commission deducted before profit.
#'
#' A sliding scale and a profit commission need the premium set first, and
#' cannot be combined with swing rating or paid reinstatements. The tower's
#' results report each as its own component ([apply_tower()]).
#'
#' @param layer An [xol_layer].
#' @param rate Flat commission rate, in `[0, 1]`.
#' @param commission Commission rates at the anchors; must not rise with the
#'   loss ratio.
#' @param loss_ratio Loss ratios of the anchors, one per commission.
#' @param share Share of the profit, in `[0, 1]`.
#' @param allowance The reinsurer's expense allowance, as a fraction of
#'   premium.
#' @returns An [xol_layer].
#' @export
#' @examples
#' qs <- with_premium_rate(quota_share("QS", 0.5), 1, 200)
#' slid <- with_sliding_scale(qs, c(0.45, 0.25, 0.19), c(0.60, 0.70, 0.80))
#' ceding_commission_for(slid, c(55, 65, 90))
#' pc <- with_profit_commission(qs, 0.25, 0.1)
#' profit_commission_for(pc, c(60, 95))
with_ceding_commission <- function(layer, rate) {
  xol_layer(ptr = rust_result(layer@ptr$with_ceding_commission(as.double(rate))))
}

#' @rdname with_ceding_commission
#' @export
with_sliding_scale <- function(layer, commission, loss_ratio) {
  xol_layer(ptr = rust_result(layer@ptr$with_sliding_scale(as.double(commission), as.double(loss_ratio))))
}

#' @rdname with_ceding_commission
#' @export
with_profit_commission <- function(layer, share, allowance = 0) {
  xol_layer(ptr = rust_result(layer@ptr$with_profit_commission(as.double(share), as.double(allowance))))
}

#' No-claims bonus
#'
#' The same layer with a no-claims bonus: `share` of the year's premium
#' returned when the layer's ceded loss over the last `years` contract
#' years (this one included) is at most `threshold`, 0 for a claims-free
#' year. The bonus is figured on its own, beside any sliding scale or
#' profit commission, on the year's premium as the layer prices it (the
#' deposit or a swing-rated premium), without reinstatement premium. The
#' tower's results report it as its own component `no_claims_bonus`, and
#' [deal_ratios()] as a deduction inside NMBF.
#'
#' `years > 1` looks back over the earlier years of a term and needs
#' [apply_tower_term()]; a single year, a grid or a ledger refuses it. Set
#' the premium first.
#'
#' @param layer An [xol_layer].
#' @param share Share of the premium returned, in `(0, 1]`.
#' @param years Contract years looked at, at least 1.
#' @param threshold The most ceded loss over those years that still earns
#'   the bonus.
#' @returns An [xol_layer].
#' @seealso [no_claims_bonus_for()] for the bonus at a year's ceded loss.
#' @export
#' @examples
#' cat <- with_premium_rate(xol_layer("20x10", 20, 10), 0.1, 20)
#' cat <- with_no_claims_bonus(cat, 0.15)
#' no_claims_bonus_for(cat, c(0, 5))
with_no_claims_bonus <- function(layer, share, years = 1, threshold = 0) {
  xol_layer(ptr = rust_result(layer@ptr$with_no_claims_bonus(
    as.double(share), as.double(years), as.double(threshold)
  )))
}

#' Deficits and credits carried over a contract term
#'
#' The same layer, carrying amounts between the years of a term
#' ([apply_tower_term()]):
#'
#' - `with_profit_commission_carry_forward()`: a year whose ceded loss
#'   exceeds `premium * (1 - allowance)` pays no profit commission and
#'   carries the excess, which later years' profits cover before any
#'   commission is paid.
#' - `with_sliding_scale_carry_forward()`: deficits (ceded loss above the
#'   last anchor's loss ratio), credits (below the first anchor's) or both.
#'   Each year adds what was carried to its own ceded loss before the
#'   commission is read off the scale, and carries what is then still beyond
#'   the scale's ends.
#'
#' Amounts are used up oldest first. Set the profit commission or sliding
#' scale first. A single year ([apply_tower()]) starts with nothing carried.
#' `profit_commissions_over()` and `ceding_commissions_over()` give the
#' commissions over consecutive years with the given ceded losses.
#'
#' @param layer An [xol_layer].
#' @param years How many later years an amount may be carried into; `NULL`
#'   (the default) until it is used up.
#' @param deficit,credit Whether to carry deficits and credits.
#' @param ceded Numeric vector of the layer's ceded loss in consecutive
#'   years, at the placed share.
#' @returns An [xol_layer]; for the `*_over()` functions, a numeric vector,
#'   one commission per year.
#' @export
#' @examples
#' qs <- with_premium_rate(quota_share("QS", 0.5), 1, 200)
#' pc <- with_profit_commission_carry_forward(with_profit_commission(qs, 0.25, 0.1))
#' profit_commissions_over(pc, c(120, 40))
#' slid <- with_sliding_scale(qs, c(0.45, 0.25), c(0.60, 0.70))
#' ceding_commissions_over(with_sliding_scale_carry_forward(slid), c(80, 55))
with_profit_commission_carry_forward <- function(layer, years = NULL) {
  xol_layer(ptr = rust_result(layer@ptr$with_profit_commission_carry_forward(nan_if_null(years))))
}

#' @rdname with_profit_commission_carry_forward
#' @export
with_sliding_scale_carry_forward <- function(layer, deficit = TRUE, credit = FALSE, years = NULL) {
  xol_layer(ptr = rust_result(layer@ptr$with_sliding_scale_carry_forward(
    isTRUE(deficit), isTRUE(credit), nan_if_null(years)
  )))
}

#' @rdname with_profit_commission_carry_forward
#' @export
profit_commissions_over <- function(layer, ceded) {
  layer@ptr$profit_commissions_over(as.double(ceded))
}

#' @rdname with_profit_commission_carry_forward
#' @export
ceding_commissions_over <- function(layer, ceded) {
  layer@ptr$ceding_commissions_over(as.double(ceded))
}

#' Swing-rated premium
#'
#' The same layer, swing rated: the year's premium is `pmin(pmax(share *
#' basic + lcm * ceded, share * minimum), share * maximum)`, with the terms
#' quoted for 100% of the layer, as in `aggregate`, and the ceded loss at the
#' placed share. It replaces the fixed premium in the tower's results
#' (component `swing_premium`). It cannot be combined with paid
#' reinstatements, a sliding scale or a profit commission.
#'
#' @param layer An [xol_layer].
#' @param basic Basic premium.
#' @param lcm Loss conversion factor, such as `100 / 80`.
#' @param minimum Minimum premium; `NULL` for `basic`.
#' @param maximum Maximum premium; `NULL` for no cap.
#' @returns An [xol_layer].
#' @seealso [retro_premium()] for the same formula on an account's loss.
#' @export
#' @examples
#' l <- with_swing_rating(xol_layer("L", 1000, 0), 0, 1.25, 100, 300)
#' premium_for(l, c(40, 200, 400))
with_swing_rating <- function(layer, basic, lcm, minimum = NULL, maximum = NULL) {
  xol_layer(ptr = rust_result(layer@ptr$with_swing_rating(
    as.double(basic), as.double(lcm), nan_if_null(minimum), nan_if_null(maximum)
  )))
}

#' Premium and commissions for a year's ceded loss
#'
#' The year's premium (swing rated, or else the layer's fixed premium),
#' ceding commission (flat or sliding), profit commission and no-claims
#' bonus (on that year alone), for each value of the layer's ceded loss at
#' the placed share.
#'
#' @param layer An [xol_layer].
#' @param ceded Numeric vector of annual ceded losses.
#' @returns A numeric vector, one entry per ceded loss.
#' @export
#' @examples
#' qs <- with_ceding_commission(with_premium_rate(quota_share("QS", 0.3), 1, 1000), 0.3)
#' premium_for(qs, 150)
#' ceding_commission_for(qs, 150)
premium_for <- function(layer, ceded) {
  layer@ptr$premium_for(as.double(ceded))
}

#' Deal scales on several layers together
#'
#' A deal's sliding-scale commission and brokerage read on the loss ratio of
#' several layers (its sections) together: the sum of the sections' keys
#' (each section's ceded loss, or its loss before annual terms with
#' [with_scales_before_annual_terms()]) over the sum of their premiums, paid
#' on that summed premium and added to what each section pays on its own.
#' Results gain `("ceding_commission", name)`, `("brokerage", name)` and,
#' when a section reads its scales before annual terms,
#' `("loss_before_terms", name)`; [deal_ratios()] takes the deal's name.
#' [tower_on_annual_grid()] gives each deal's expected commission and
#' brokerage, [tower_on_grid()] too when no section has annual terms, and
#' the cedant's P&L ledger books the deal's commission.
#'
#' @param tower A [reinsurance_tower].
#' @param name The deal's name, not a layer's or another deal's.
#' @param sections At least two layer names, each layer with a positive
#'   fixed premium (no swing rating or paid reinstatements) and in no other
#'   deal.
#' @param commission,loss_ratio The sliding scale's anchors, as in
#'   [with_sliding_scale()]; `NULL` for none.
#' @param brokerage A flat brokerage rate on the deal's premium, or `NULL`.
#' @param brokerage_rate,brokerage_loss_ratio A brokerage scale's anchors
#'   instead, as in [with_brokerage_scale()].
#' @param carry_deficit,carry_credit Carry the deal commission's deficits or
#'   credits between the years of a term, on the deal's key.
#' @param carry_years How many later years a carried amount lasts; `NULL`
#'   without limit.
#' @param brokerage_within_commission_range Hold the brokerage key inside
#'   the deal commission's range.
#' @returns The [reinsurance_tower] with the deal. Its `deal_names`
#'   property lists its deals.
#' @export
#' @examples
#' a <- with_premium_rate(aggregate_stop_loss("A", 50, 0), 1, 100)
#' b <- with_premium_rate(aggregate_stop_loss("B", Inf, 50), 1, 100)
#' tw <- with_deal_scale(reinsurance_tower(list(a, b)), "deal", c("A", "B"),
#'   commission = c(0.35, 0.15), loss_ratio = c(0.5, 0.9))
#' result <- apply_tower(tw, 160)
#' draw_matrix(deal_ratios(tw, result, "deal"))
with_deal_scale <- function(tower, name, sections, commission = NULL, loss_ratio = NULL,
                            brokerage = NULL, brokerage_rate = NULL,
                            brokerage_loss_ratio = NULL, carry_deficit = FALSE,
                            carry_credit = FALSE, carry_years = NULL,
                            brokerage_within_commission_range = FALSE) {
  num <- function(x) if (is.null(x)) double() else as.double(x)
  ptr <- rust_result(tower@ptr$with_deal_scale(
    as.character(name), as.character(sections), num(commission), num(loss_ratio),
    num(brokerage), num(brokerage_rate), num(brokerage_loss_ratio),
    isTRUE(carry_deficit), isTRUE(carry_credit), num(carry_years),
    isTRUE(brokerage_within_commission_range)
  ))
  reinsurance_tower(ptr = ptr)
}

#' @rdname premium_for
#' @export
ceding_commission_for <- function(layer, ceded) {
  layer@ptr$ceding_commission_for(as.double(ceded))
}

#' Brokerage and other deductions from a layer's premium
#'
#' The same layer with what a reinsurer deducts from its premium, each its
#' own component in the tower's results ([apply_tower()]) and its own ratio
#' in [deal_ratios()]:
#'
#' - `with_brokerage()`: a flat `rate` of the year's premium.
#' - `with_brokerage_scale()`: the rate at the year's loss ratio, linear
#'   between the anchors `(rate, loss_ratio)` and flat beyond the first and
#'   last, as a sliding scale; it may rise or fall. Set the premium first;
#'   it cannot be combined with swing rating or paid reinstatements.
#' - `with_deduction()`: a TPA fee, tax, reinsurance cost, a fronting fee or
#'   a manager's fee, as a rate of the year's premium (`basis = "premium"`),
#'   of its ceded loss (`"loss"`) or an amount (`"fixed"`), under its
#'   `label`. `inside_nmbf = FALSE` keeps it outside the nominal margin
#'   before fees, as a manager's fee.
#' - `with_scales_before_annual_terms()`: both sliding scales (commission
#'   and brokerage) read the loss ratio before the annual terms, the placed
#'   share of the year's recoveries before the annual deductible, corridor
#'   and annual limit, over the premium. A loss-ratio cap stated as
#'   `aggregate_limit` then caps the ceded loss but not what the scales
#'   read; the results gain `("loss_before_terms", <layer>)`. The grid
#'   methods and the P&L ledger refuse such a layer with annual terms and a
#'   sliding scale.
#' - `with_brokerage_within_commission_range()`: the brokerage scale reads
#'   its loss ratio held inside the sliding-scale commission's range.
#'
#' `brokerage_for()` and `deduction_for()` give the amounts at given ceded
#' losses.
#'
#' @param layer An [xol_layer].
#' @param rate Brokerage rate (in `[0, 1]`), or the rates at the anchors.
#' @param loss_ratio Loss ratios of the anchors, one per rate.
#' @param label The deduction's name, distinct from the layer's other
#'   deductions and from the kinds the results and the deal ratios use.
#' @param value The rate, or the amount for `basis = "fixed"`.
#' @param basis `"premium"`, `"loss"` or `"fixed"`.
#' @param inside_nmbf Whether the nominal margin before fees counts it.
#' @param ceded Numeric vector of ceded losses, at the placed share.
#' @returns An [xol_layer]; for `brokerage_for()` and `deduction_for()` a
#'   numeric vector, one amount per ceded loss.
#' @export
#' @examples
#' qs <- with_premium_rate(quota_share("QS", 0.5), 1, 200)
#' brokerage_for(with_brokerage(qs, 0.025), 70)
#' brokerage_for(with_brokerage_scale(qs, c(0.03, 0.01), c(0.5, 0.8)), c(40, 65, 95))
#' taxed <- with_deduction(with_deduction(qs, "tax", 0.03), "tpa", 0.02, basis = "loss")
#' deduction_for(taxed, "tpa", 70)
#' taxed@deductions
with_brokerage <- function(layer, rate) {
  xol_layer(ptr = rust_result(layer@ptr$with_brokerage(as.double(rate))))
}

#' @rdname with_brokerage
#' @export
with_brokerage_scale <- function(layer, rate, loss_ratio) {
  xol_layer(ptr = rust_result(layer@ptr$with_brokerage_scale(as.double(rate), as.double(loss_ratio))))
}

#' @rdname with_brokerage
#' @export
with_deduction <- function(layer, label, value, basis = "premium", inside_nmbf = TRUE) {
  xol_layer(ptr = rust_result(layer@ptr$with_deduction(
    as.character(label), as.double(value), as.character(basis), isTRUE(inside_nmbf)
  )))
}

#' @rdname with_brokerage
#' @export
with_scales_before_annual_terms <- function(layer) {
  xol_layer(ptr = layer@ptr$with_scales_before_annual_terms())
}

#' @rdname with_brokerage
#' @export
with_brokerage_within_commission_range <- function(layer) {
  xol_layer(ptr = layer@ptr$with_brokerage_within_commission_range())
}

#' @rdname with_brokerage
#' @export
brokerage_for <- function(layer, ceded) {
  layer@ptr$brokerage_for(as.double(ceded))
}

#' @rdname with_brokerage
#' @export
deduction_for <- function(layer, label, ceded) {
  rust_result(layer@ptr$deduction_for(as.character(label), as.double(ceded)))
}

#' Deal ratios of a layer or a deal
#'
#' Each simulation's ratios of one layer or one deal ([with_deal_scale()])
#' in a result of this tower
#' ([apply_tower()] or [apply_tower_term()]), every amount over the year's
#' premium for the placed share (fixed or swing rated; reinstatement
#' premiums are not in it). With `d` the deductions ([with_brokerage()]):
#' `total_deductions = CC + PC + BK + sum(d)`, `combined_ratio = loss_ratio
#' + total_deductions`, `margin = 1 - combined_ratio`, and `nmbf` the
#' margin plus the deductions kept outside it. For a deal, every amount is
#' summed over its sections with the deal's own commission and brokerage
#' added, over the sections' premium together; a section's own ratios
#' leave the deal's scales out.
#'
#' @param tower A [reinsurance_tower].
#' @param result A [predictive_distribution] from applying `tower`.
#' @param layer The layer's or the deal's name.
#' @returns A [predictive_distribution] with dimension `ratio` (and `year`
#'   for a term): `loss_ratio`, `loss_ratio_before_terms` for a layer whose
#'   scales read it, `ceding_commission`, `profit_commission`,
#'   `no_claims_bonus` and `brokerage` where the layer has them, each deduction by its label,
#'   `total_deductions`, `combined_ratio`, `nmbf` and `margin`.
#' @export
#' @examples
#' cover <- with_premium_rate(aggregate_stop_loss("cover", 120, 0), 1, 100)
#' cover <- with_sliding_scale(cover, c(0.3, 0.1), c(0.5, 0.9))
#' cover <- with_brokerage(cover, 0.025)
#' cover <- with_deduction(cover, "tax", 0.03)
#' cover <- with_deduction(cover, "manager_fee", 0.05, inside_nmbf = FALSE)
#' tw <- reinsurance_tower(list(cover))
#' ratios <- deal_ratios(tw, apply_tower(tw, c(40, 70, 150)), "cover")
#' draw_matrix(ratios)
deal_ratios <- function(tower, result, layer) {
  predictive_distribution(ptr = rust_result(tower@ptr$deal_ratios(result@ptr, as.character(layer))))
}

#' @rdname premium_for
#' @export
profit_commission_for <- function(layer, ceded) {
  layer@ptr$profit_commission_for(as.double(ceded))
}

#' @rdname premium_for
#' @export
no_claims_bonus_for <- function(layer, ceded) {
  layer@ptr$no_claims_bonus_for(as.double(ceded))
}

#' Retrospectively rated premium
#'
#' `pmin(pmax(basic + lcm * losses, minimum), maximum)`: the premium of a
#' retrospectively rated policy for each value of the account's loss (net of
#' any reinsurance that inures to it), as `aggregate`'s `RetroTerms`. For a
#' retro plan, `basic` and `lcm` include the tax multiplier.
#'
#' @param losses Numeric vector of annual losses.
#' @param basic Basic premium.
#' @param lcm Loss conversion factor.
#' @param minimum Minimum premium; `NULL` for `basic`.
#' @param maximum Maximum premium; `NULL` for no cap.
#' @returns A numeric vector, one premium per loss.
#' @seealso [with_swing_rating()] for a swing-rated reinsurance layer.
#' @export
#' @examples
#' retro_premium(c(0, 500, 1500), basic = 1000, lcm = 1.1, maximum = 2500)
retro_premium <- function(losses, basic, lcm, minimum = NULL, maximum = NULL) {
  rust_result(retro_premium_rust(
    as.double(losses), as.double(basic), as.double(lcm), nan_if_null(minimum), nan_if_null(maximum)
  ))
}

# extendr refuses NA for a double, so a missing term travels as NaN.
nan_if_null <- function(x) if (is.null(x)) NaN else as.double(x)

#' Quota share
#'
#' Cedes `cession` of every loss: an [xol_layer] with unlimited cover from 0
#' and `share = cession`.
#'
#' @param name Layer name, unique within a tower.
#' @param cession Ceded fraction, in `(0, 1]`.
#' @returns An [xol_layer].
#' @export
#' @examples
#' ceded(quota_share("QS", 0.4), c(10, 5))
quota_share <- function(name, cession) {
  xol_layer(ptr = rust_result(XolLayer$quota_share(as.character(name), as.double(cession))))
}

#' Surplus treaty
#'
#' Each risk cedes the part of its sum insured above the retention line
#' `retention`, up to `lines` lines, and the same share of every loss on it:
#' `min(max(SI - retention, 0), lines * retention) / SI`. With a retention of
#' 1m and 9 lines (a capacity of 9m), a 5m risk cedes 80% and a 20m risk
#' 45%. The events must carry sums insured ([events_from_years()] with
#' `sums_insured`); it can inure to a per-risk excess of loss in a later
#' stage of an [inuring_tower()]. Applying it to an aggregate loss or on the
#' grid is refused: it works risk by risk.
#'
#' @param name Layer name, unique within a tower.
#' @param retention The retention line; positive.
#' @param lines Number of lines of capacity; positive.
#' @returns An [xol_layer].
#' @export
#' @examples
#' s <- surplus_treaty("surplus", 1e6, 9)
#' ceded(s, c(2e6, 2e6), sums_insured = c(5e6, 20e6))
surplus_treaty <- function(name, retention, lines) {
  xol_layer(ptr = rust_result(XolLayer$surplus(as.character(name), as.double(retention),
                                                as.double(lines))))
}

#' Aggregate stop-loss
#'
#' `limit` xs `retention` on the year's total loss: an [xol_layer] with
#' unlimited cover from 0, annual deductible `retention` and annual limit
#' `limit`. It covers the total of the losses it sees: gross, or net of
#' earlier stages in an [inuring_tower()].
#'
#' @param name Layer name, unique within a tower.
#' @param limit Annual limit; may be `Inf`.
#' @param retention Annual retention.
#' @returns An [xol_layer].
#' @export
#' @examples
#' ceded(aggregate_stop_loss("SL", 50, 100), c(60, 70))
aggregate_stop_loss <- function(name, limit, retention) {
  xol_layer(ptr = rust_result(XolLayer$stop_loss(
    as.character(name), as.double(limit), as.double(retention)
  )))
}

#' Ceded loss for one year
#'
#' A loss that is negative or not finite is an error: it is usually a loss
#' stored with the sign of money paid out, which [read_ylt()] reads with
#' `losses_negative = TRUE`.
#'
#' @param layer An [xol_layer].
#' @param losses Numeric vector of one year's losses.
#' @param ... Arguments of a method: `sums_insured`, for a
#'   [surplus_treaty()], the sum insured of the risk each loss hit, one per
#'   loss.
#' @returns A single number.
#' @export
#' @examples
#' ceded(xol_layer("L", 10, 5), c(8, 20, 12))
#' ceded(surplus_treaty("S", 1e6, 9), c(2e6, 2e6), sums_insured = c(5e6, 20e6))
ceded <- S7::new_generic("ceded", "layer", function(layer, losses, ...) S7::S7_dispatch())

S7::method(ceded, xol_layer) <- function(layer, losses, sums_insured = NULL, ...) {
  if (is.null(sums_insured)) return(rust_result(layer@ptr$ceded(as.double(losses)), S7::S7_generic_call()))
  rust_result(layer@ptr$ceded_with_sums_insured(as.double(losses), as.double(sums_insured)))
}

#' Ceded loss per event
#'
#' Takes one year's losses as chronological: the annual deductible absorbs
#' the first recoveries and the annual limit stops the last ones. The entries
#' sum to [ceded()].
#'
#' @param layer An [xol_layer].
#' @param losses Numeric vector of one year's losses, in time order.
#' @param ... Unused; for methods.
#' @returns A numeric vector, one entry per loss.
#' @export
#' @examples
#' l <- xol_layer("L", 10, 5, aggregate_deductible = 4, aggregate_limit = 15)
#' ceded_by_event(l, c(8, 20, 12))
ceded_by_event <- S7::new_generic("ceded_by_event", "layer", function(layer, losses, ...) S7::S7_dispatch())

S7::method(ceded_by_event, xol_layer) <- function(layer, losses, ...) {
  rust_result(layer@ptr$ceded_by_event(as.double(losses)), S7::S7_generic_call())
}

#' How often a layer is attached and used up in simulated years
#'
#' Counts `events`' years as the first stage of a tower sees them: the gross
#' events, and the aggregate part for a layer without occurrence terms
#' (a quota share or a stop loss), which counts toward the annual terms but
#' is no occurrence. `p_attach` is the share of years with an occurrence
#' above the attachment, `p_exhaust_occurrence` with one at or above
#' attachment plus limit, and `p_exhaust_annual` in which the annual limit
#' (the aggregate limit, or the limit times one plus the reinstatements) is
#' used up. Each has its binomial standard error (`*_se`), to set beside an
#' event loss table's per-occurrence [occurrence_layer_statistics()].
#'
#' @param layer An [xol_layer].
#' @param events An [event_set].
#' @returns A named list: `n_years`, the three probabilities and their
#'   standard errors, `occurrences_mean` and `occurrences_se` (occurrences
#'   a year that reach the layer), `ceded_mean` and `ceded_given_attach`
#'   (the mean ceded loss over the attached years, `NaN` when none is).
#' @export
#' @examples
#' layer <- xol_layer("10x10", 10, 10, reinstatements = 1)
#' years <- events_from_years(list(5, 12, 25, c(25, 30)))
#' s <- layer_trial_statistics(layer, years)
#' c(s$p_attach, s$p_exhaust_occurrence, s$p_exhaust_annual)
layer_trial_statistics <- function(layer, events) {
  if (!S7::S7_inherits(layer, xol_layer)) stop("layer must be an xol_layer()", call. = FALSE)
  if (!S7::S7_inherits(events, event_set)) stop("events must be an event_set", call. = FALSE)
  rust_result(layer@ptr$trial_statistics(events@ptr))
}

#' Reinstatement premium for one year
#'
#' With layer loss `L` at 100% after annual terms,
#' `premium * sum(rate_k * min(max(L - k * limit, 0), limit) / limit)` over
#' `k = 0, 1, ...`; zero when reinstatements are free. Pro rata as to time,
#' the limit each loss uses up is charged at `1 - t`, its time's share of the
#' year left.
#'
#' @param layer An [xol_layer].
#' @param losses Numeric vector of one year's losses, in time order.
#' @param ... Arguments of a method: `times`, for a layer pro rata as to
#'   time, each loss's time as the fraction of the year elapsed; without them
#'   its premium is `NaN`.
#' @returns A single number.
#' @export
#' @examples
#' l <- xol_layer("10x10", 10, 10, premium = 2, reinstatement_rates = c(1, 0.5))
#' reinstatement_premium(l, c(15, 25))
reinstatement_premium <- S7::new_generic(
  "reinstatement_premium", "layer", function(layer, losses, ...) S7::S7_dispatch()
)

S7::method(reinstatement_premium, xol_layer) <- function(layer, losses, times = NULL, ...) {
  rust_result(layer@ptr$reinstatement_premium(as.double(losses), as.double(times)))
}
S7::method(print, xol_layer) <- function(x, ...) {
  cat(sprintf("<xol_layer> %s: %s xs %s, share %s\n", x@name,
              format(x@limit), format(x@attachment), format(x@share)))
  invisible(x)
}

#' Reinsurance tower
#'
#' Layers applied to the same ground-up losses, in one stage. For inuring
#' order, use [inuring_tower()] or [inuring_graph()].
#'
#' @param layers A list of [xol_layer] objects with unique names.
#' @param ptr Internal: an existing tower to wrap.
#' @returns A `reinsurance_tower` object; apply it with [apply_tower()]. Its
#'   `stages` property gives each layer's stage, from 1, and `deal_names`
#'   the deals added by [with_deal_scale()]. On a graph, `stages` gives the
#'   depths from 1 and `inures_to` gives the direct pairs in tower order.
#'   On an ordinary tower `inures_to` is `NULL`.
#' @export
#' @examples
#' tw <- reinsurance_tower(list(xol_layer("5x5", 5e6, 5e6), xol_layer("15x10", 15e6, 10e6)))
#' tw@layer_names
reinsurance_tower <- S7::new_class(
  "reinsurance_tower",
  package = "prospicio",
  properties = list(
    ptr = S7::new_S3_class("ReinsuranceTower"),
    layer_names = S7::new_property(S7::class_character, getter = function(self) self@ptr$layer_names()),
    stages = S7::new_property(S7::class_double, getter = function(self) self@ptr$stages()),
    inures_to = S7::new_property(S7::class_any, getter = function(self) self@ptr$inures_to()),
    deal_names = S7::new_property(S7::class_character, getter = function(self) self@ptr$deal_names()),
    cover_basis = S7::new_property(S7::class_any, getter = function(self) self@ptr$cover_basis()),
    interlocking = S7::new_property(S7::class_logical, getter = function(self) self@ptr$interlocking())
  ),
  constructor = function(layers, ptr = NULL) {
    if (is.null(ptr)) {
      ptr <- rust_result(ReinsuranceTower$new(lapply(layers, function(l) l@ptr)))
    }
    S7::new_object(S7::S7_object(), ptr = ptr)
  }
)

#' Reinsurance tower with inuring order
#'
#' Stages apply in order: each stage's layers see the losses net of all
#' earlier stages, event by event, with annual terms used up in event order
#' (see [ceded_by_event()]).
#'
#' @param stages A list of stages, each a list of [xol_layer] objects. Layer
#'   names must be unique across stages.
#' @returns A [reinsurance_tower].
#' @export
#' @examples
#' # A 50% quota share inures to the benefit of a 5 xs 5 cover.
#' tw <- inuring_tower(list(list(quota_share("QS", 0.5)), list(xol_layer("5x5", 5, 5))))
#' tw@stages
#' tower_ceded(tw, 30)
inuring_tower <- function(stages) {
  ptrs <- lapply(stages, function(stage) lapply(stage, function(l) l@ptr))
  reinsurance_tower(ptr = rust_result(ReinsuranceTower$inuring(ptrs)))
}

#' Reinsurance tower with pairwise inuring order
#'
#' A pair `c("X", "A")` makes X inure to A. Each layer sees the losses
#' net of its direct and indirect predecessors, each deducted once per
#' event. Independent layers both see gross. Cycles are errors.
#'
#' @param layers A list of [xol_layer] objects with unique names.
#' @param inures_to A list of character pairs, predecessor first.
#' @returns A [reinsurance_tower] ordered by depth and then by input order.
#' @export
#' @examples
#' tw <- inuring_graph(list(quota_share("X", 0.5), quota_share("A", 0.25)),
#'                     list(c("X", "A")))
#' tower_ceded(tw, 100)
inuring_graph <- function(layers, inures_to) {
  valid <- function(p) is.character(p) && length(p) == 2L && !anyNA(p)
  if (!is.list(inures_to) || !all(vapply(inures_to, valid, logical(1)))) {
    stop("inures_to must be a list of pairs of layer names", call. = FALSE)
  }
  ptrs <- lapply(layers, function(l) l@ptr)
  from <- vapply(inures_to, `[[`, character(1), 1L)
  to <- vapply(inures_to, `[[`, character(1), 2L)
  reinsurance_tower(ptr = rust_result(ReinsuranceTower$inuring_graph(ptrs, from, to)))
}

#' Save and load reinsurance towers as JSON
#'
#' `tower_to_json()` writes a programme as a versioned JSON document: every
#' stage and layer with all its terms, numbers bit for bit. A tower built by
#' [inuring_graph()] saves the direct pairs in format version 15.
#' `tower_from_json()` reads it back to an equal tower, rebuilding each
#' layer through the same checks as [xol_layer()], so a document with an
#' impossible term is refused.
#'
#' `tower_to_json_with_panel()` writes the tower's document with a
#' [reinsurer_panel] under `"panel"`, at format version 11, and
#' `tower_from_json_with_panel()` reads both back; `tower_from_json()`
#' reads such a document's tower alone. The panel is written as it is:
#' whether its lines name the tower's layers and sum to 1 is checked when
#' it is applied ([apply_panel()]).
#'
#' @param tower A [reinsurance_tower].
#' @param panel A [reinsurer_panel].
#' @param text A document written by `tower_to_json()` or
#'   `tower_to_json_with_panel()`.
#' @returns `tower_to_json()` and `tower_to_json_with_panel()`: a single
#'   string. `tower_from_json()`: a [reinsurance_tower].
#'   `tower_from_json_with_panel()`: `list(tower, panel)`, the panel `NULL`
#'   when the document has no `"panel"` or its `"panel"` is `null`; a
#'   `"panel"` that is neither a JSON object nor `null` is refused.
#' @export
#' @examples
#' tw <- inuring_tower(list(list(surplus_treaty("S", 1e6, 4)),
#'                          list(xol_layer("XL", 2e6, 1e6))))
#' text <- tower_to_json(tw)
#' identical(tower_to_json(tower_from_json(text)), text)
#' panel <- panel_line(reinsurer_panel(list(reinsurer("Re A", 0.02, 0.4))), "Re A", "XL", 1)
#' both <- tower_from_json_with_panel(tower_to_json_with_panel(tw, panel))
#' identical(panel_to_json(both$panel), panel_to_json(panel))
tower_to_json <- function(tower) tower@ptr$to_json()

#' @rdname tower_to_json
#' @export
tower_from_json <- function(text) {
  reinsurance_tower(ptr = rust_result(ReinsuranceTower$from_json(as.character(text))))
}

#' @rdname tower_to_json
#' @export
tower_to_json_with_panel <- function(tower, panel) {
  check_panel(panel)
  rust_result(tower@ptr$to_json_with_panel(panel@ptr))
}

#' @rdname tower_to_json
#' @export
tower_from_json_with_panel <- function(text) {
  both <- rust_result(ReinsuranceTower$from_json_with_panel(as.character(text)))
  list(
    tower = reinsurance_tower(ptr = both$tower),
    panel = if (is.null(both$panel)) NULL else reinsurer_panel(ptr = both$panel)
  )
}

#' Ceded loss of each layer in a tower for one year
#'
#' @param tower A [reinsurance_tower].
#' @param losses Numeric vector of one year's losses, in time order.
#' @returns A named numeric vector, one entry per layer.
#' @export
#' @examples
#' tw <- reinsurance_tower(list(xol_layer("5x5", 5, 5), xol_layer("10x10", 10, 10)))
#' tower_ceded(tw, c(7, 30))
tower_ceded <- function(tower, losses) {
  stats::setNames(rust_result(tower@ptr$ceded(as.double(losses))), tower@layer_names)
}

#' Apply a reinsurance tower to simulated years
#'
#' With an `event_set` each year's individual losses go through the tower.
#' With a [predictive_distribution] (a reserve bootstrap, modelled premium
#' risk) each simulation's total is one aggregate loss: an adverse
#' development cover or loss portfolio transfer on reserves, a stop-loss or
#' quota share on premium risk. An occurrence layer then sees the total as
#' one occurrence, so it acts as an aggregate excess of loss. A numeric
#' vector holds plain annual losses, one per simulation, each taken the same
#' way, with no `event_set` or [predictive_distribution] to build.
#'
#' A contract stated on the loss ratio is a layer on money amounts: a
#' loss-ratio cap `c` on subject premium `P` is
#' `aggregate_stop_loss(name, c * P, 0)` with `with_premium_rate(layer, 1, P)`,
#' so the ceded loss ratio is the capped one, and a sliding scale keyed on it is [with_sliding_scale()].
#' To key the scales on the loss ratio before the cap, state the cap as
#' `aggregate_limit` and use [with_scales_before_annual_terms()]. A deal of
#' several sections is one layer per section, each scale reading its own
#' section's loss ratio, and the amounts add; [ceding_commission_for()]
#' evaluates a scale at any ceded loss.
#'
#' @param tower A [reinsurance_tower].
#' @param events An `event_set` from [simulate_events()], a
#'   [predictive_distribution], or a numeric vector of annual losses.
#' @param ... Unused; for methods.
#' @returns A [predictive_distribution] with dimensions `kind` and `layer`:
#'   `("gross", "ground_up")`, `("ceded", <layer name>)` per layer,
#'   `("net", "retained")`, then `("reinstatement_premium", <layer name>)` per
#'   layer with paid reinstatements, `("swing_premium", <layer name>)` per
#'   swing-rated layer, `("ceding_commission", <layer name>)` per layer with a
#'   flat or sliding commission, `("profit_commission", <layer name>)` per
#'   layer with a profit commission, `("brokerage", <layer name>)` per layer
#'   with brokerage, `(<label>, <layer name>)` per deduction and
#'   `("loss_before_terms", <layer name>)` per layer whose scales read it
#'   ([with_brokerage()]; [deal_ratios()] turns them into ratios). `aggregate(result, keep = "kind")` gives
#'   gross, total ceded and net per year; net is a loss, before premiums and
#'   commissions. Take one kind with [select_components()] before joining it
#'   to a book: summing over `kind` adds gross, ceded and net together.
#'   With labels on the events ([with_labels()]) the label dimensions follow
#'   `kind` and `layer`: gross, each layer's ceded loss and net come once per
#'   row of the events' `label_combinations`, each the sum over that
#'   combination's events (a layer's split by event under its `allocation`),
#'   and the other components get `""` labels; `aggregate(result, keep =
#'   c("kind", "layer"))` gives back the unlabelled result.
#' @export
#' @examples
#' ev <- simulate_events(poisson_count(2), lognormal_from_mean_cv(3e6, 1.5), 1000, seed = 7)
#' tw <- reinsurance_tower(list(xol_layer("5x5", 5e6, 5e6)))
#' res <- apply_tower(tw, ev)
#' aggregate(res, keep = "kind")@keys
#' cover <- with_sliding_scale(
#'   with_premium_rate(aggregate_stop_loss("cover", 120, 0), 1, 100),
#'   c(0.3, 0.1), c(0.5, 0.9)
#' )
#' annual <- apply_tower(reinsurance_tower(list(cover)), c(40, 70, 150))
#' draw_matrix(annual)
apply_tower <- S7::new_generic("apply_tower", "tower", function(tower, events, ...) S7::S7_dispatch())

S7::method(apply_tower, reinsurance_tower) <- function(tower, events, ...) {
  # The call is a promise that rust_result() forces only on an error, so the
  # method also runs when called directly, outside dispatch.
  ptr <- rust_result(if (S7::S7_inherits(events, predictive_distribution)) {
    tower@ptr$apply_aggregate(events@ptr)
  } else if (is.numeric(events)) {
    tower@ptr$apply_annual(as.double(events))
  } else {
    tower@ptr$apply(events@ptr)
  }, S7::S7_generic_call())
  predictive_distribution(ptr = ptr)
}
#' Reinsurance tower over a contract term
#'
#' Applies the tower to consecutive years of the same simulated paths:
#' `years[[t]]` holds year `t`'s losses, and simulation `j` of every year
#' belongs to path `j`. Each year's ceded and net loss and premiums are what
#' [apply_tower()] gives for that year alone; a profit commission or sliding
#' scale that carries deficits or credits forward
#' ([with_profit_commission_carry_forward()]) reads what the path's earlier
#' years left. [term_years()] splits one simulation into the years of a term.
#'
#' @param tower A [reinsurance_tower].
#' @param years A list of [event_set]s, or of [predictive_distribution]s
#'   (each simulation's total taken as one aggregate loss), one per year,
#'   each with the same number of simulations.
#' @returns A [predictive_distribution] with dimensions `kind`, `layer` and
#'   `year`: each of [apply_tower()]'s components once per year, `year` from
#'   1.
#' @export
#' @examples
#' qs <- with_premium_rate(quota_share("QS", 1), 1, 100)
#' qs <- with_profit_commission_carry_forward(with_profit_commission(qs, 0.25, 0.1))
#' ev <- simulate_events(poisson_count(2), lognormal_from_mean_cv(30, 1), 3000, seed = 7)
#' term <- apply_tower_term(reinsurance_tower(list(qs)), term_years(ev, 3))
#' term@dims
apply_tower_term <- function(tower, years) {
  if (!is.list(years) || length(years) == 0) {
    stop("years must be a non-empty list", call. = FALSE)
  }
  ptrs <- lapply(years, function(y) y@ptr)
  ptr <- if (S7::S7_inherits(years[[1]], predictive_distribution)) {
    tower@ptr$apply_aggregate_term(ptrs)
  } else {
    tower@ptr$apply_term(ptrs)
  }
  predictive_distribution(ptr = rust_result(ptr))
}

#' Reinsurance tower on a timeline
#'
#' `with_cover_basis()` sets the tower's cover basis, which
#' `apply_tower_timeline()` needs. A tower is one programme, so the basis is
#' one for all its layers. `apply_tower_timeline()` splits a [timeline()]
#' into contract years under that basis ([timeline_years()]) and applies the
#' tower to them as [apply_tower_term()] does.
#'
#' @param tower A [reinsurance_tower].
#' @param basis `"losses_occurring"` (contract years by accident period) or
#'   `"risks_attaching"` (by underwriting period).
#' @param timeline A [timeline()].
#' @param exposure A matrix of shares, one row per underwriting year and
#'   one column per accident month ([uniform_exposure()]); under losses
#'   occurring only its number of rows is used.
#' @returns `with_cover_basis()` the [reinsurance_tower] with the basis (its
#'   `cover_basis` property, `NULL` until set); `apply_tower_timeline()` a
#'   [predictive_distribution] as [apply_tower_term()] gives.
#' @export
#' @examples
#' ev <- events_from_years(list(100), times = list(13.5 / 24))
#' shares <- matrix(0, 2, 24)
#' shares[1, 14] <- 0.25
#' shares[2, 14] <- 0.75
#' tw <- with_cover_basis(reinsurance_tower(list(xol_layer("XL", 50, 20))), "risks_attaching")
#' rad <- apply_tower_timeline(tw, timeline(ev, 24), shares)
#' draw_matrix(select_components(rad, "kind", "ceded"))
with_cover_basis <- function(tower, basis) {
  reinsurance_tower(ptr = rust_result(tower@ptr$with_cover_basis(as.character(basis))))
}

#' Interlocking contracts under risks attaching
#'
#' Under risks attaching an event that several underwriting years write
#' falls to each by its share. With interlocking each contract's limit is
#' cut, for that event, by the year's share of the event's loss across the
#' programme's underwriting years in the term, so the event cannot use a
#' limit in each year. The retention is not cut, and each year's annual
#' terms (aggregate deductible and limit, reinstatements and their
#' premiums) apply to its recoveries. Under losses occurring it changes
#' nothing. Off by default.
#'
#' @param tower A [reinsurance_tower].
#' @param on Interlock (`TRUE`) or not.
#' @returns The [reinsurance_tower]; its `interlocking` property says
#'   which.
#' @export
#' @examples
#' ev <- events_from_years(list(100), times = list(13.5 / 24))
#' shares <- matrix(0, 2, 24)
#' shares[1, 14] <- 0.25
#' shares[2, 14] <- 0.75
#' tw <- with_cover_basis(reinsurance_tower(list(xol_layer("XL", 50, 20))), "risks_attaching")
#' tw <- with_interlocking(tw)
#' draw_matrix(select_components(apply_tower_timeline(tw, timeline(ev, 24), shares), "kind", "ceded"))
with_interlocking <- function(tower, on = TRUE) {
  reinsurance_tower(ptr = tower@ptr$with_interlocking(isTRUE(on)))
}

#' A layer scoped to some perils or classes
#'
#' The layer covers only the losses whose label `label` takes one of
#' `values`: a windstorm treaty on a multi-peril event set is scoped to
#' `with_scope(layer, "peril", "windstorm")`. Its occurrence and annual
#' terms see only those losses, so another peril's events neither use its
#' annual limit nor count toward its deductible, and the losses it does not
#' cover pass to the next inuring stage whole. That differs from reading
#' one label's share of an unscoped layer, whose annual terms every peril
#' uses up. A tower with a scoped layer needs labelled events
#' ([apply_tower()] on an [event_set], [apply_tower_term()],
#' [apply_tower_timeline()]) and refuses the grids and annual losses.
#' [filter_events()] gives the losses such a layer sees.
#'
#' @param layer An [xol_layer].
#' @param label A label dimension of the events.
#' @param values At least one value; at least one must occur.
#' @returns The [xol_layer]; its `scope` property is `list(label, values)`,
#'   `NULL` for every loss.
#' @seealso [filter_events()]
#' @export
#' @examples
#' ev <- with_labels(events_from_years(list(c(20, 15))), list(peril = c("quake", "wind")))
#' xl <- xol_layer("10x5", 10, 5, aggregate_limit = 15)
#' key <- list("ceded", "10x5", "wind")
#' mean(marginal(apply_tower(reinsurance_tower(list(with_scope(xl, "peril", "wind"))), ev), key))
#' mean(marginal(apply_tower(reinsurance_tower(list(xl)), ev), key))
with_scope <- function(layer, label, values) {
  xol_layer(ptr = rust_result(layer@ptr$with_scope(as.character(label), as.character(values))))
}

#' Franchise, nth-event and top-and-drop covers
#'
#' Three catastrophe structures on a layer:
#'
#' - `with_franchise()`: a franchise deductible. An occurrence at or above
#'   the attachment is paid from the ground up, `min(x, limit)`, and one
#'   below it pays nothing. On the loss basis only.
#' - `with_disappearing()`: a disappearing deductible, `aggregate`'s `y xs
#'   d1 to d2 disappearing`. The retention falls linearly from the
#'   attachment `d1` to 0 as the loss rises from `d1` to `end`: a loss pays
#'   nothing up to `d1`, `k (x - d1)` with `k = end / (end - d1)` up to
#'   `end` and the whole loss above, each capped at the limit. On the loss
#'   basis only.
#' - `occurrence_moments()`: the first three raw moments of one
#'   occurrence's recovery at 100% for a ground-up `severity`, exact for an
#'   ordinary, franchise or disappearing deductible. Divide by the
#'   severity's survival at the attachment for a loss that reaches the
#'   layer, as `aggregate` reports a layered severity.
#' - `with_nth_event()`: only the `n`-th and later events of a year whose
#'   loss to the layer exceeds `threshold` are covered; earlier ones, and
#'   events at or below the threshold, cede nothing. Events count in the
#'   order given, chronological when the event set has times.
#'   `with_nth_event(layer, 1, attachment)` is the plain layer.
#' - `with_top_and_drop()`: the layer sits at its own attachment until the
#'   annual limit of the layer named `underlying` (earlier in the same
#'   stage, with an annual limit) is used up, and from the next event
#'   attaches at `attachment`, with the same occurrence and annual limits.
#'   A drop-down whose underlying layer never exhausts is the plain layer.
#'
#' Nth-event and top-and-drop covers read the order of a year's events, so
#' the grids ([tower_on_grid()]) and annual losses refuse them; apply the
#' tower to an [event_set].
#'
#' @param layer An [xol_layer].
#' @param n The first event covered, at least 1.
#' @param threshold The loss an event must exceed to count.
#' @param underlying The name of the layer whose exhaustion drops this one.
#' @param attachment The attachment after the drop, below the layer's own.
#' @param end Where a disappearing deductible's retention reaches 0, above
#'   the attachment.
#' @param severity A severity distribution, such as [lognormal()].
#' @returns The [xol_layer]; its `franchise`, `nth_event` (`c(n,
#'   threshold)`) and `drop_down` (`list(underlying, attachment)`)
#'   properties show the terms.
#' @export
#' @examples
#' f <- with_franchise(xol_layer("F", 20, 5))
#' ceded_by_event(f, c(4, 5, 12, 30))
#' d <- with_disappearing(xol_layer("D", 300, 50), 100)
#' ceded_by_event(d, c(40, 75, 250, 400))
#' x <- lognormal_from_mean_cv(100, 1)
#' occurrence_moments(d, x)[1] / survival(x, 50) # aggregate's 112.608
#' second <- with_nth_event(xol_layer("2nd", 10, 5), 2, 5)
#' ceded_by_event(second, c(12, 3, 9, 20))
#' lower <- xol_layer("lower", 10, 10, aggregate_limit = 20)
#' top <- with_top_and_drop(xol_layer("top", 10, 30), "lower", 10)
#' ev <- events_from_years(list(c(25, 25, 25, 40)))
#' events(ceded_events(reinsurance_tower(list(lower, top)), ev, "top"), 1)
with_franchise <- function(layer) {
  xol_layer(ptr = rust_result(layer@ptr$with_franchise()))
}

#' @rdname with_franchise
#' @export
with_disappearing <- function(layer, end) {
  xol_layer(ptr = rust_result(layer@ptr$with_disappearing(as.double(end))))
}

#' @rdname with_franchise
#' @export
occurrence_moments <- function(layer, severity) {
  rust_result(layer@ptr$occurrence_moments(severity@ptr))
}

#' @rdname with_franchise
#' @export
with_nth_event <- function(layer, n, threshold) {
  xol_layer(ptr = rust_result(layer@ptr$with_nth_event(as.double(n), as.double(threshold))))
}

#' @rdname with_franchise
#' @export
with_top_and_drop <- function(layer, underlying, attachment) {
  xol_layer(ptr = rust_result(layer@ptr$with_top_and_drop(as.character(underlying), as.double(attachment))))
}

#' A tower's ceded losses by event
#'
#' Each event's ceded loss to the named layers, summed over them, as an
#' [event_set]: the input to an occurrence retro on a reinsurer's own
#' cessions. Each layer's split by event is the one [apply_tower()]'s labels
#' use (after the layer's annual terms, at its share, behind any earlier
#' inuring stage), so in every year the set's losses add to the layers'
#' ceded total. The events keep their times and labels; events that cede
#' nothing are left out, sums insured are dropped, and a named layer that
#' sees the aggregate part passes its ceded part on as the set's aggregate
#' part. Join several deals' sets with [merge_event_sets()], and group one
#' event's cessions into one occurrence with [hours_clause()].
#'
#' @param tower A [reinsurance_tower].
#' @param events An [event_set].
#' @param layers Names of the tower's layers.
#' @returns An [event_set] with as many years.
#' @export
#' @examples
#' ev <- events_from_years(list(c(20, 8, 15), 4))
#' tw <- reinsurance_tower(list(xol_layer("10x5", 10, 5, aggregate_limit = 15)))
#' ce <- ceded_events(tw, ev, "10x5")
#' events(ce, 1)
#' events(ce, 2)
ceded_events <- function(tower, events, layers) {
  event_set(ptr = rust_result(tower@ptr$ceded_events(events@ptr, as.character(layers))))
}

#' @rdname with_cover_basis
#' @export
apply_tower_timeline <- function(tower, timeline, exposure) {
  exposure <- as.matrix(exposure)
  predictive_distribution(ptr = rust_result(tower@ptr$apply_timeline(
    timeline@ptr, as.double(t(exposure)), as.double(nrow(exposure))
  )))
}

S7::method(print, reinsurance_tower) <- function(x, ...) {
  cat(sprintf("<reinsurance_tower> %s\n", paste(x@layer_names, collapse = ", ")))
  invisible(x)
}

#' Reinsurance tower on the aggregate grid
#'
#' Exact annual distributions of gross, each layer's ceded loss and net, by
#' FFT, with no sampling error. Each layer's per-occurrence recoveries form a
#' severity grid, which is compounded with the same claim count; annual terms
#' and the share then apply to the total. With attachments, limits and annual
#' terms on multiples of the step, the grids are exact for the discretized
#' problem. Otherwise losses between points are split between their
#' neighbours: means stay exact and `on_points` is `FALSE`.
#'
#' The grids are marginal: use [apply_tower()] on simulated events for joint
#' results. `net` is given when no layer has annual terms, or when the last
#' stage is a single aggregate cover such as an [aggregate_stop_loss()]; otherwise it is
#' `NULL`. A tower whose annual terms inure to a later stage is rejected,
#' because those terms depend on event order.
#'
#' @param tower A [reinsurance_tower].
#' @param frequency A [poisson_count], [negative_binomial_count] or [binomial_count].
#' @param severity A [grid_distribution].
#' @param points Number of points in every aggregate grid.
#' @returns A list with `gross` (a [grid_distribution] whose `report`
#'   describes the compound calculation), `ceded` (a named list of
#'   [grid_distribution]s at the placed share; a share `c` gives step
#'   `c * step`), `stage_ceded` (one [grid_distribution] per stage, its
#'   layers' total cession, or `NULL` for a stage of several layers one of
#'   which has annual terms) with `stage_sizes` (the layers in each), `net`
#'   (a [grid_distribution] or `NULL`), `total_ceded` (the whole tower's
#'   cession, a [grid_distribution], or `NULL` when it is not one compound
#'   total: several layers with annual terms, or an aggregate cover after
#'   per-occurrence stages; see [tower_quote()]),
#'   `expected_reinstatement_premium` (named, 0 without paid reinstatements),
#'   `expected_premium` (the swing-rated premium's mean, or else the fixed
#'   premium), `expected_ceding_commission`, `expected_profit_commission`,
#'   `expected_no_claims_bonus` (each named, 0 without the term), `expected_deal_ceding_commission`
#'   and `expected_deal_brokerage` (each deal's, by its name, read on its
#'   sections' loss ratio together; a deal whose section has annual terms
#'   is an error here, as their sum is not one compound) and `on_points`.
#' @export
#' @examples
#' sev <- grid_distribution(1, c(0, 0.4, 0.3, 0.2, 0.1))
#' tw <- reinsurance_tower(list(xol_layer("2x2", 2, 2)))
#' r <- tower_on_grid(tw, poisson_count(3), sev, points = 200)
#' mean(r$ceded[["2x2"]])
#' r$on_points
tower_on_grid <- function(tower, frequency, severity, points) {
  r <- rust_result(tower@ptr$on_grid(frequency@ptr, severity@ptr, as.double(points)))
  names <- tower@layer_names
  list(
    gross = grid_distribution(ptr = r$gross),
    ceded = stats::setNames(lapply(r$ceded, function(p) grid_distribution(ptr = p)), names),
    stage_ceded = lapply(r$stage_ceded, function(p) if (is.null(p)) NULL else grid_distribution(ptr = p)),
    stage_sizes = r$stage_sizes,
    net = if (is.null(r$net)) NULL else grid_distribution(ptr = r$net),
    total_ceded = if (is.null(r$total_ceded)) NULL else grid_distribution(ptr = r$total_ceded),
    expected_reinstatement_premium = stats::setNames(r$expected_reinstatement_premium, names),
    expected_premium = stats::setNames(r$expected_premium, names),
    expected_ceding_commission = stats::setNames(r$expected_ceding_commission, names),
    expected_profit_commission = stats::setNames(r$expected_profit_commission, names),
    expected_no_claims_bonus = stats::setNames(r$expected_no_claims_bonus, names),
    expected_deal_ceding_commission = stats::setNames(r$expected_deal_ceding_commission, r$deal_names),
    expected_deal_brokerage = stats::setNames(r$expected_deal_brokerage, r$deal_names),
    on_points = r$on_points
  )
}

#' Joint annual gross, ceded and net distributions
#'
#' Compound each claim and its cession together, then apply annual
#' terms. A single layer can have annual terms. The grid uses memory
#' proportional to the square of `points`.
#'
#' @param tower A [reinsurance_tower()].
#' @param frequency A claim count.
#' @param severity A [grid_distribution] of claim amounts.
#' @param points Points per axis. The maximum is 2048.
#' @returns A list with `gross_ceded`, `gross_net` and `ceded_net` as in
#'   [fft_bivariate()], and `report` with FFT diagnostics for gross and
#'   unlimited recovery before annual terms.
#' @export
#' @examples
#' sev <- grid_distribution(1, c(0, 0.5, 0.5))
#' tw <- reinsurance_tower(list(xol_layer("occ", 1, 1)))
#' j <- tower_joint_on_grid(tw, poisson_count(2), sev, 64)
#' j$ceded_net$correlation
#' joint_mean_above(j$gross_net, 3)
tower_joint_on_grid <- function(tower, frequency, severity, points) {
  r <- rust_result(tower@ptr$joint_on_grid(frequency@ptr, severity@ptr, as.double(points)))
  report <- r$gross_ceded$report
  r$gross_ceded$report <- NULL
  list(gross_ceded = joint_result(r$gross_ceded), gross_net = joint_result(r$gross_net),
       ceded_net = joint_result(r$ceded_net), report = report)
}

#' Conditional mean on a joint loss grid
#'
#' @param joint A pair of losses from [tower_joint_on_grid()] or [fft_bivariate()].
#' @param threshold Condition on amounts strictly above this number.
#' @param axis Axis to condition on. Use 1 for rows and 2 for columns.
#' @returns Mean of the other amount. An empty conditioning event gives an error,
#'   as does a probability no larger than machine epsilon times the longer axis.
#' @export
joint_mean_above <- function(joint, threshold, axis = 1) {
  m <- joint$density
  rust_result(joint_mean_above_rust(as.double(t(m)), nrow(m), ncol(m),
                                   as.double(joint$steps), as.double(axis), as.double(threshold)))
}

#' A tower on an annual loss distribution
#'
#' Applies a tower to an annual loss on a grid, each year's total treated as
#' one loss (as [apply_tower()] does for a predictive distribution's
#' total): a quota share or a stop-loss priced on a loss-ratio or
#' annual-loss distribution, with its expected sliding-scale or profit
#' commission. Every layer's terms are a function of the annual total, so
#' inuring stages and annual terms are all allowed, and the net always
#' exists. The expectations are exact for the grid; the ceded and net grids
#' are exact when their losses fall on grid points (`on_points`).
#'
#' @param tower A [reinsurance_tower] or [inuring_tower].
#' @param annual A [grid_distribution] of the annual loss.
#' @returns A list as [tower_on_grid()]'s, without `stage_ceded`: `gross`,
#'   `ceded` (named), `net`, `expected_reinstatement_premium`,
#'   `expected_premium`, `expected_ceding_commission`,
#'   `expected_profit_commission`, `expected_no_claims_bonus` (each named),
#'   `expected_deal_ceding_commission`, `expected_deal_brokerage` (by deal)
#'   and `on_points`.
#' @export
#' @examples
#' probs <- numeric(81)
#' probs[c(51, 61, 71, 81)] <- 0.25 # loss ratios 50% to 80% on 100
#' qs <- with_ceding_commission(with_deposit_premium(quota_share("QS", 0.4), 100), 0.3)
#' r <- tower_on_annual_grid(reinsurance_tower(list(qs)), grid_distribution(1, probs))
#' mean(r$ceded[["QS"]])
#' r$expected_ceding_commission
tower_on_annual_grid <- function(tower, annual) {
  r <- rust_result(tower@ptr$on_annual_grid(annual@ptr))
  names <- tower@layer_names
  list(
    gross = grid_distribution(ptr = r$gross),
    ceded = stats::setNames(lapply(r$ceded, function(p) grid_distribution(ptr = p)), names),
    net = grid_distribution(ptr = r$net),
    expected_reinstatement_premium = stats::setNames(r$expected_reinstatement_premium, names),
    expected_premium = stats::setNames(r$expected_premium, names),
    expected_ceding_commission = stats::setNames(r$expected_ceding_commission, names),
    expected_profit_commission = stats::setNames(r$expected_profit_commission, names),
    expected_no_claims_bonus = stats::setNames(r$expected_no_claims_bonus, names),
    expected_deal_ceding_commission = stats::setNames(r$expected_deal_ceding_commission, r$deal_names),
    expected_deal_brokerage = stats::setNames(r$expected_deal_brokerage, r$deal_names),
    on_points = r$on_points
  )
}

#' Price each view of a tower on the grid
#'
#' Prices the gross, every layer's cession and the net of [tower_on_grid()]
#' each on its own by a distortion, as the Python package `aggregate`'s
#' `reins_price_df`: the expected loss, the premium (the distorted
#' expectation, [risk_measure()]), the margin `premium - loss` and the loss
#' ratio `loss / premium`. A concave distortion's prices are subadditive, so
#' then the ceded and net premiums together are at least the gross premium.
#'
#' @param grids The result of [tower_on_grid()].
#' @param distortion A [distortion].
#' @returns A data frame with columns `view` (`"gross"`, each layer's name,
#'   `"stage_<k>"` for the total cession of each stage with several layers
#'   that has one, `"net"` when the tower has a net grid), `loss`,
#'   `premium`, `margin` and `loss_ratio`.
#' @export
#' @examples
#' sev <- grid_distribution(1, c(0, 0.4, 0.3, 0.2, 0.1))
#' tw <- reinsurance_tower(list(xol_layer("2x2", 2, 2)))
#' r <- tower_on_grid(tw, poisson_count(3), sev, points = 200)
#' tower_price(r, distortion("proportional_hazard", 0.7))
tower_price <- function(grids, distortion) {
  # A one-layer stage's total is its layer, already a view.
  stages <- grids$stage_ceded
  keep <- which(grids$stage_sizes > 1 & !vapply(stages, is.null, logical(1)))
  totals <- if (length(keep)) stats::setNames(stages[keep], paste0("stage_", keep)) else list()
  views <- c(list(gross = grids$gross), grids$ceded, totals,
             if (!is.null(grids$net)) list(net = grids$net))
  loss <- vapply(views, mean, numeric(1))
  premium <- vapply(views, function(g) risk_measure(g, distortion), numeric(1))
  data.frame(view = names(views), loss = unname(loss), premium = unname(premium),
             margin = unname(premium - loss), loss_ratio = unname(loss / premium))
}

#' Statistics of a per-occurrence layer
#'
#' The numbers on a reinsurance submission for `share` of `limit` xs
#' `attachment` per occurrence on a severity grid, as the Python package
#' `aggregate`'s `reins_stats_df`: the chances that a claim reaches the
#' layer, `P(X > attachment)` (exclusive), and exhausts it,
#' `P(X >= attachment + limit)` (inclusive); the chance of a loss to the
#' layer in the year; the loss on line, the annual ceded mean over
#' `share * limit` (0 for an unlimited layer); and the moments of the excess
#' count (the count thinned to the claims that reach the layer), the layer
#' severity given a loss to it and the annual ceded loss. The share scales
#' the moments exactly.
#'
#' @param frequency A [poisson_count], [negative_binomial_count] or [binomial_count].
#' @param severity A [grid_distribution].
#' @param limit Per-occurrence limit; may be `Inf`.
#' @param attachment Attachment.
#' @param share Placed share, in `(0, 1]`.
#' @returns A list with `pr_attach`, `pr_detach`, `pr_loss`, `loss_on_line`,
#'   and `count`, `severity` and `aggregate`, each a named vector as
#'   [compound_moments()].
#' @export
#' @examples
#' sev <- grid_distribution(1, c(0, 0.4, 0.3, 0.2, 0.1))
#' s <- occurrence_layer_statistics(poisson_count(3), sev, limit = 2, attachment = 2)
#' s$pr_attach
#' s$aggregate
occurrence_layer_statistics <- function(frequency, severity, limit, attachment, share = 1) {
  r <- rust_result(occurrence_layer_statistics_rust(
    frequency@ptr, severity@ptr, as.double(share), as.double(limit), as.double(attachment)
  ))
  names <- c("mean", "variance", "third_cumulant", "cv", "skew")
  for (k in c("count", "severity", "aggregate")) r[[k]] <- stats::setNames(r[[k]], names)
  r
}

#' Statistics of a total cession and of an aggregate cover
#'
#' `occurrence_cession_statistics()` is the total cession of several
#' per-occurrence layers side by side, as the Python package `aggregate`'s
#' `Ceded` column of `reins_stats_df`: a claim cedes the sum of
#' `share * min(max(x - attachment, 0), limit)` over the layers. It gives the
#' chance a claim reaches the lowest layer and of a loss in the year, the
#' loss on line over the placed limits, and the moments of the ceded loss
#' per ground-up claim and in the year, exact for the grid.
#' `aggregate_layer_statistics()` is a layer of an annual total, an
#' aggregate cover such as a stop loss: the chances of reaching
#' (`P(S > attachment)`, also the chance of a loss to it) and exhausting it
#' (`P(S >= attachment + limit)`), the loss on line and the moments of the
#' ceded loss.
#'
#' @inheritParams occurrence_layer_statistics
#' @param limits,attachments,shares One per layer; `shares` is recycled.
#' @param annual A [grid_distribution] of the annual total the cover sees,
#'   such as `tower_on_grid()`'s `gross` or `net`.
#' @param limit,attachment,share The aggregate cover.
#' @returns `occurrence_cession_statistics()`: a list with `pr_attach`,
#'   `pr_loss`, `loss_on_line`, `severity` and `aggregate`.
#'   `aggregate_layer_statistics()`: a list with `pr_attach`, `pr_detach`,
#'   `loss_on_line` and `aggregate`. Moments are named vectors as
#'   [compound_moments()].
#' @export
#' @examples
#' sev <- grid_distribution(1, c(0, 0.4, 0.3, 0.2, 0.1))
#' occurrence_cession_statistics(poisson_count(3), sev, limits = c(1, 2), attachments = c(1, 2))
#' annual <- tower_on_grid(reinsurance_tower(list(xol_layer("2x2", 2, 2))),
#'                         poisson_count(3), sev, points = 200)$gross
#' aggregate_layer_statistics(annual, limit = 5, attachment = 6)
occurrence_cession_statistics <- function(frequency, severity, limits, attachments, shares = 1) {
  shares <- rep_len(as.double(shares), length(limits))
  r <- rust_result(occurrence_cession_statistics_rust(
    frequency@ptr, severity@ptr, shares, as.double(limits), as.double(attachments)
  ))
  names <- c("mean", "variance", "third_cumulant", "cv", "skew")
  for (k in c("severity", "aggregate")) r[[k]] <- stats::setNames(r[[k]], names)
  r
}

#' @rdname occurrence_cession_statistics
#' @export
aggregate_layer_statistics <- function(annual, limit, attachment, share = 1) {
  r <- rust_result(aggregate_layer_statistics_rust(
    annual@ptr, as.double(share), as.double(limit), as.double(attachment)
  ))
  r$aggregate <- stats::setNames(r$aggregate, c("mean", "variance", "third_cumulant", "cv", "skew"))
  r
}

#' A per-risk excess of loss inuring to a cat cover
#'
#' A per-risk layer applied to each risk's loss within an event, with an
#' event limit capping the sum of its recoveries from one event, and the
#' events net of its cession for a tower of cat layers. Each risk's
#' recovery is the layer's occurrence terms on its loss; an event's
#' recoveries are summed and capped at `event_limit`; the layer's annual
#' terms then use up the events' capped recoveries in order, at its share.
#' The layer must be a plain per-risk layer on the loss basis.
#'
#' @param layer An [xol_layer].
#' @param years A list of years, each a list of events, each a numeric
#'   vector of the losses of the risks the event hits.
#' @param event_limit The most the layer recovers from one event, at 100%;
#'   `NULL` for none.
#' @param times `NULL`, or a list of numeric vectors: each event's time in
#'   the year, passed to the net events.
#' @param seed Recorded on the net event set.
#' @returns A list with `ceded` (each year's cession), `ceded_by_event` (a
#'   list of numeric vectors) and `net`, an [event_set] for
#'   [apply_tower()].
#' @export
#' @examples
#' r <- per_risk_inuring(xol_layer("PR", 5, 5), list(list(c(12, 8, 15))), event_limit = 10)
#' r$ceded
#' events(r$net, 1)
#' tower_ceded(reinsurance_tower(list(xol_layer("Cat", 20, 10))), events(r$net, 1))
per_risk_inuring <- function(layer, years, event_limit = NULL, times = NULL, seed = 0) {
  r <- rust_result(per_risk_inuring_rust(
    layer@ptr, lapply(years, function(y) lapply(y, as.double)),
    if (is.null(event_limit)) NaN else as.double(event_limit),
    if (is.null(times)) NULL else lapply(times, as.double), as.double(seed)
  ))
  list(ceded = r$ceded, ceded_by_event = r$ceded_by_event, net = event_set(ptr = r$net))
}

#' A per-risk excess of loss on an event set of risks
#'
#' [per_risk_inuring()] on an [event_set] whose losses are risks' losses and
#' whose occurrence ids ([with_occurrence_ids()]) group the risks hit by one
#' event (#1383); a risk without an id is an event of its own. Each risk's
#' recovery is the layer's occurrence terms on its loss; an event's
#' recoveries are summed and capped at `event_limit`; the layer's annual
#' terms then use up the events' capped recoveries in order, at its share.
#' Each event's cession is split back to its risks pro rata to their
#' recoveries. The net keeps each risk's labels and id, so a cat tower on it
#' reads each event net across classes and splits its result by class.
#'
#' @param layer An [xol_layer].
#' @param events An [event_set] without an aggregate part.
#' @param event_limit The most the layer recovers from one event, at 100%;
#'   `NULL` for none.
#' @returns A list with `ceded` (each year's cession), `ceded_events` (each
#'   risk's cession, risks ceding nothing left out) and `net` (each risk's
#'   net loss), the last two [event_set] objects.
#' @export
#' @examples
#' ev <- with_occurrence_ids(events_from_years(list(c(12, 8, 15))), c(1, 1, 1))
#' r <- per_risk_inuring_events(xol_layer("PR", 5, 5), ev, event_limit = 10)
#' r$ceded
#' occurrence_losses(r$net, 1)
per_risk_inuring_events <- function(layer, events, event_limit = NULL) {
  r <- rust_result(per_risk_inuring_events_rust(
    layer@ptr, events@ptr, if (is.null(event_limit)) NaN else as.double(event_limit)
  ))
  list(ceded = r$ceded, ceded_events = event_set(ptr = r$ceded_events),
       net = event_set(ptr = r$net))
}

#' Solvency II probability of default
#'
#' The standard formula's probability of default of a counterparty
#' (Delegated Regulation (EU) 2015/35, Art 199). `solvency2_probability_by_step()`
#' takes a counterparty's credit quality step (Art 199(2)): steps 0 to 6 give
#' 0.002 %, 0.01 %, 0.05 %, 0.24 %, 1.2 %, 4.2 % and 4.2 %.
#' `solvency2_probability_by_ratio()` takes an unrated insurance or reinsurance
#' undertaking's solvency ratio (Art 199(3)), linear between the points
#' 196 % (0.01 %), 175 % (0.05 %), 150 % (0.1 %), 125 % (0.2 %), 122 %
#' (0.24 %), 100 % (0.5 %), 95 % (1.2 %) and 75 % (4.2 %), 0.01 % at or above
#' 196 % and 4.2 % at or below 75 %. An undertaking that does not meet its MCR
#' has 4.2 %.
#'
#' @param step The credit quality step, a whole number from 0 to 6.
#' @param scr_ratio The solvency ratio as a fraction: 1.5 for 150 % (150 would
#'   give 0.01 %); not `NaN` or negative.
#' @returns A number.
#' @seealso [solvency2_type1()], [solvency2_reinsurance_lgd()].
#' @export
#' @examples
#' solvency2_probability_by_step(3)
#' solvency2_probability_by_ratio(1.375)
solvency2_probability_by_step <- function(step) {
  rust_result(solvency2_probability_by_step_rust(as.double(step)))
}

#' @rdname solvency2_probability_by_step
#' @export
solvency2_probability_by_ratio <- function(scr_ratio) {
  rust_result(solvency2_probability_by_ratio_rust(as.double(scr_ratio)))
}

#' Solvency II loss given default of a reinsurance arrangement
#'
#' `max(lgd_share * (recoverables + 0.5 * risk_mitigation) - factor *
#' collateral, 0)`, Delegated Regulation (EU) 2015/35, Art 192(2).
#'
#' @param recoverables The best estimate of the amounts recoverable from the
#'   arrangement and the corresponding debtors.
#' @param risk_mitigation `RM_re`, the arrangement's risk-mitigating effect on
#'   underwriting risk (Art 196).
#' @param collateral The risk-adjusted value of the collateral (Art 197),
#'   non-negative.
#' @param lgd_share 0.5, or 0.9 for a counterparty with 60 % or more of its
#'   assets under collateral arrangements; any value in `[0, 1]` is accepted.
#' @param factor The factor of Art 197(7) on the collateral, in `[0, 1]`: F
#'   (1 or 0.5) with the 50 % share; with the 90 % share F' (1 or 0.18)
#'   until 2027-01-29 and F''' (1 or 0.9) from 2027-01-30 (Delegated
#'   Regulation (EU) 2026/269).
#' @returns A number.
#' @seealso [solvency2_type1()].
#' @export
#' @examples
#' solvency2_reinsurance_lgd(100, 40, 30)
#' solvency2_reinsurance_lgd(100, 40, 30, lgd_share = 0.9, factor = 0.18)
solvency2_reinsurance_lgd <- function(recoverables, risk_mitigation, collateral,
                                      lgd_share = 0.5, factor = 1) {
  rust_result(solvency2_reinsurance_lgd_rust(
    as.double(recoverables), as.double(risk_mitigation), as.double(collateral),
    as.double(lgd_share), as.double(factor)
  ))
}

#' Solvency II capital requirement for type 1 exposures
#'
#' The standard formula's counterparty default charge on type 1 exposures
#' (Delegated Regulation (EU) 2015/35, Arts 200 and 201). The exposures are
#' grouped by probability of default; `v_inter` sums over every ordered pair
#' of groups, the diagonal included, `PD_j (1 - PD_j) PD_k (1 - PD_k) /
#' (1.25 (PD_j + PD_k) - PD_j PD_k)` times the groups' total losses given
#' default (a term whose two probabilities are both 0 is 0, EIOPA Q&A 2530
#' and Art 201(2)(a) as amended by 2026/269),
#' and `v_intra` sums `1.5 PD_j (1 - PD_j) / (2.5 - PD_j)` times each group's
#' squared losses given default. The charge `scr` is `3 sigma` if
#' `sigma = sqrt(v_inter + v_intra)` is at most 7 % of the total loss given
#' default, `5 sigma` if at most 20 %, and the total otherwise.
#'
#' @param pd Each exposure's probability of default, in `[0, 1]`. Each
#'   element is one single name exposure (Art 199(1)); Art 201(3) squares
#'   each one's loss given default, so one reinsurer split over several
#'   elements with the same probability understates `v_intra`.
#' @param lgd Each exposure's loss given default, non-negative, as
#'   [solvency2_reinsurance_lgd()] gives it for a reinsurer.
#' @returns A list with `v_inter`, `v_intra`, `sigma`, `total_lgd` and `scr`.
#' @seealso [solvency2_probability_by_step()], [solvency2_reinsurance_lgd()].
#' @export
#' @examples
#' t <- solvency2_type1(pd = c(0.0005, 0.001), lgd = c(30, 45))
#' t$scr
solvency2_type1 <- function(pd, lgd) {
  rust_result(solvency2_type1_rust(as.double(pd), as.double(lgd)))
}

#' A reinsurer on a panel
#'
#' A reinsurer's one-year probability of default, the recovery rate on what
#' it owes when it defaults, the collateral held against it and its loading
#' on the systematic factor, for a [reinsurer_panel()].
#'
#' @param name The reinsurer's name, unique on a panel.
#' @param probability One-year probability of default, in `[0, 1]`.
#' @param recovery Share of the uncollateralised exposure recovered on
#'   default, in `[0, 1]`.
#' @param collateral Collateral held against this reinsurer (a trust fund or
#'   letter of credit), netted once across all its layers: finite and
#'   non-negative.
#' @param correlation The loading `rho` on the systematic factor, in
#'   `[0, 1)`: 0 is independent default, and a larger `rho` moves the
#'   defaults into the years with the largest driver without changing how
#'   often the reinsurer defaults.
#' @param ptr Internal: an existing reinsurer to wrap.
#' @returns A `reinsurer` object, with properties `name`, `probability`,
#'   `recovery`, `collateral` and `correlation`.
#' @seealso [reinsurer_panel()] to put reinsurers on a tower's layers.
#' @export
#' @examples
#' r <- reinsurer("Re A", 0.002, 0.4, collateral = 1e6, correlation = 0.3)
#' r@probability
#' r@collateral
reinsurer <- S7::new_class(
  "reinsurer",
  package = "prospicio",
  properties = list(
    ptr = S7::new_S3_class("PanelReinsurer"),
    name = S7::new_property(S7::class_character, getter = function(self) self@ptr$name()),
    probability = S7::new_property(S7::class_double, getter = function(self) self@ptr$probability()),
    recovery = S7::new_property(S7::class_double, getter = function(self) self@ptr$recovery()),
    collateral = S7::new_property(S7::class_double, getter = function(self) self@ptr$collateral()),
    correlation = S7::new_property(S7::class_double, getter = function(self) self@ptr$correlation())
  ),
  constructor = function(name, probability, recovery, collateral = 0, correlation = 0, ptr = NULL) {
    if (is.null(ptr)) {
      ptr <- rust_result(PanelReinsurer$new(
        as.character(name), as.double(probability), as.double(recovery),
        as.double(collateral), as.double(correlation)
      ))
    }
    S7::new_object(S7::S7_object(), ptr = ptr)
  }
)

S7::method(print, reinsurer) <- function(x, ...) {
  cat(sprintf("<reinsurer> %s: probability %s, recovery %s, collateral %s, correlation %s\n",
              x@name, format(x@probability), format(x@recovery), format(x@collateral),
              format(x@correlation)))
  invisible(x)
}

#' Reinsurer default on a tower
#'
#' A panel holds the reinsurers on a tower and their signed lines, and
#' draws which reinsurers default in each of a tower's simulated years
#' (`docs/design/reinsurer-default.md`). `reinsurer_panel()` builds a panel
#' with no lines; `panel_line()` adds lines, each a share of a layer's
#' ceded loss (after the layer's `share`); `panel_driver()` ranks the years
#' by another quantity than the gross loss; `apply_panel()` gives the
#' tower's result after default and `panel_by_reinsurer()` each reinsurer's
#' credit loss, exposure and default; `apply_panel_term()` and
#' `panel_by_reinsurer_term()` do the same over a term's paths
#' ([apply_tower_term()]).
#'
#' Reinsurer `r`'s exposure in a year is `E = sum over l of s_rl X_l`, with
#' `X_l` layer `l`'s ceded loss and `s_rl` its line; if it defaults, the
#' cedant loses `(1 - R_r) (E - C_r)^+`, with `R_r` its recovery rate and
#' `C_r` its collateral. Defaults follow Vasicek's one-factor model: given
#' the year's factor `z`, reinsurer `r` defaults with probability
#' `pnorm((qnorm(p_r) - sqrt(rho_r) z) / sqrt(1 - rho_r))`, and
#' `z = -qnorm(U)`, where `U` is the year's rank by its driver (the gross
#' loss, or `panel_driver()`), ties broken at random, so the worst years
#' have the highest probability of default. Each year draws from its own
#' random stream, so the result has the same bits on any number of threads.
#'
#' Over a term each row is a path, and a default is final: a reinsurer that
#' defaults in year `t` of a path is in default in every later year of it.
#' The collateral is held once per reinsurer and path and is used up: in
#' each year in default the collateral still held is set against that
#' year's exposure, and what it covered is gone for the later years. Each
#' path-year's factor comes from its driver ranked among all path-years (a
#' driver is given path-major: year `t` of path `j` at `(j - 1) * n_years +
#' t`). Each path draws from its own stream, its years in order, so a term
#' of one year draws as `apply_panel()` does on that year. With a constant
#' probability `p` and independent default (correlation 0), a reinsurer is
#' in default by year `t` with probability `1 - (1 - p)^t`. With a
#' correlation above 0 this holds only when the years' drivers are
#' independent and identically distributed: the ranks are taken over all
#' path-years together, so a driver that trends from year to year moves
#' defaults between years.
#'
#' The lines of a layer the panel names must sum to 1 (to 1e-9), and every
#' layer a line names must be in the result; both are checked when the
#' panel is applied, since a panel is built before it meets a tower. A
#' layer the panel does not name carries no credit risk.
#'
#' `apply_panel_term()` and `panel_by_reinsurer_term()` stop with an error
#' for an `n_years` that is not a whole number of at least 1, a one-year
#' result, a result whose years are not exactly 1 to `n_years`, a driver
#' without one value per path-year, a result the panel was already applied
#' to, lines that break the rules above, or a seed that is not a
#' non-negative whole number.
#' `apply_panel()` and `panel_by_reinsurer()` likewise refuse a term.
#'
#' @param reinsurers A list of [reinsurer] objects with unique names.
#' @param panel A `reinsurer_panel`.
#' @param reinsurer,layer,line The reinsurer's name, the layer's name and
#'   the line, in `(0, 1]`; equal lengths (or length 1, at least one), one
#'   line each.
#' @param by_year One finite value per simulated year, in the order of the
#'   tower's result (over a term, one per path-year, path-major).
#' @param result A tower's one-year result from [apply_tower()] (on an
#'   [event_set], a [predictive_distribution] or annual losses), or for
#'   `apply_panel_term()` and `panel_by_reinsurer_term()` a term's paths
#'   from [apply_tower_term()].
#' @param n_years The term's years; the result's years must be exactly 1 to
#'   `n_years`.
#' @param seed The default draws' seed, a non-negative whole number; their
#'   streams are apart from the events' even with the events' seed.
#' @param ptr Internal: an existing panel to wrap.
#' @returns `reinsurer_panel()`, `panel_line()` and `panel_driver()`: a
#'   `reinsurer_panel`, whose `reinsurers` property lists its [reinsurer]
#'   objects and `reinsurer_names` property their names, in panel order,
#'   whose `setoff` property is its [panel_setoff] (`NULL` without one) and
#'   whose `factor` property is its [panel_factor] (the Gaussian unless
#'   [panel_with_factor()] set another).
#'   `apply_panel()`: a [predictive_distribution]
#'   with the result's components, copied bit for bit, then
#'   `("credit_loss", <layer>)` for every layer of the result (zero on a
#'   layer the panel does not name), `("recovered", <layer>)`, the layer's
#'   ceded loss less its credit loss, and `("net_after_default",
#'   "retained")`, the net loss plus the year's credit loss; a reinsurer's
#'   credit loss is split over its layers in proportion to its exposure on
#'   each, and on a labelled result the new components get `""` labels.
#'   `panel_by_reinsurer()`: a [predictive_distribution] with dimensions
#'   `kind` and `reinsurer`: `("credit_loss", r)`, `("exposure", r)` (after
#'   collateral) and `("default", r)` (1 or 0) for every reinsurer, from the
#'   same draws as `apply_panel()` with the same seed.
#'   `apply_panel_term()`: the term's components, copied bit for bit, then
#'   for each year in turn the components `apply_panel()` adds, with the
#'   year as the last key. `panel_by_reinsurer_term()`: dimensions `kind`,
#'   `reinsurer` and `year`, `panel_by_reinsurer()`'s components for each
#'   year, the exposure after the collateral still held at the start of the
#'   year and `default` 1 in every year from the one the reinsurer defaults
#'   in.
#' @seealso [reinsurer()], [apply_tower()], [solvency2_type1()] for the
#'   Solvency II standard formula's charge.
#' @export
#' @examples
#' years <- apply_tower(reinsurance_tower(list(xol_layer("10x10", 10, 10))), c(5, 15, 30))
#' # Re A certainly defaults and pays back 40% of what it owes.
#' panel <- reinsurer_panel(list(reinsurer("Re A", 1, 0.4), reinsurer("Re B", 0, 0.4)))
#' panel <- panel_line(panel, c("Re A", "Re B"), "10x10", c(0.5, 0.5))
#' after <- apply_panel(panel, years, seed = 7)
#' marginal(after, list("credit_loss", "10x10"))@draws
#' marginal(after, list("net_after_default", "retained"))@draws
#' draw_matrix(panel_by_reinsurer(panel, years, seed = 7))
#' # Over a term: one path of two years, ceding 5 and then 10. Re C
#' # certainly defaults, recovers nothing and has collateral of 8: year 1
#' # uses 5 of it, year 2 the 3 left.
#' term <- apply_tower_term(
#'   reinsurance_tower(list(xol_layer("10x10", 10, 10))),
#'   list(events_from_years(list(15)), events_from_years(list(25)))
#' )
#' re_c <- reinsurer("Re C", 1, 0, collateral = 8)
#' panel_c <- panel_line(reinsurer_panel(list(re_c)), "Re C", "10x10", 1)
#' after <- apply_panel_term(panel_c, term, n_years = 2)
#' marginal(after, list("credit_loss", "10x10", 2L))@draws
#' draw_matrix(panel_by_reinsurer_term(panel_c, term, n_years = 2))
reinsurer_panel <- S7::new_class(
  "reinsurer_panel",
  package = "prospicio",
  properties = list(
    ptr = S7::new_S3_class("ReinsurerPanel"),
    reinsurer_names = S7::new_property(
      S7::class_character, getter = function(self) self@ptr$reinsurer_names()
    ),
    reinsurers = S7::new_property(
      S7::class_list,
      getter = function(self) lapply(self@ptr$reinsurers(), function(p) reinsurer(ptr = p))
    ),
    setoff = S7::new_property(S7::class_any, getter = function(self) {
      p <- self@ptr$setoff_model()
      if (is.null(p)) NULL else panel_setoff(ptr = p)
    }),
    factor = S7::new_property(
      S7::class_any, getter = function(self) panel_factor(ptr = self@ptr$factor_model())
    )
  ),
  constructor = function(reinsurers, ptr = NULL) {
    if (is.null(ptr)) {
      if (S7::S7_inherits(reinsurers, reinsurer)) reinsurers <- list(reinsurers)
      ptrs <- lapply(reinsurers, function(r) {
        if (!S7::S7_inherits(r, reinsurer)) {
          stop("reinsurers must all be reinsurer objects", call. = FALSE)
        }
        r@ptr
      })
      ptr <- rust_result(ReinsurerPanel$new(ptrs))
    }
    S7::new_object(S7::S7_object(), ptr = ptr)
  }
)

S7::method(print, reinsurer_panel) <- function(x, ...) {
  cat(sprintf("<reinsurer_panel> %s\n", paste(x@reinsurer_names, collapse = ", ")))
  invisible(x)
}

#' @rdname reinsurer_panel
#' @export
panel_line <- function(panel, reinsurer, layer, line) {
  check_panel(panel)
  args <- list(as.character(reinsurer), as.character(layer), as.double(line))
  if (any(lengths(args) == 0L)) {
    stop("reinsurer, layer and line must each have at least one value", call. = FALSE)
  }
  n <- max(lengths(args))
  if (any(!lengths(args) %in% c(1L, n))) {
    stop("reinsurer, layer and line must have equal lengths or length 1", call. = FALSE)
  }
  args <- lapply(args, rep_len, n)
  ptr <- panel@ptr
  for (k in seq_len(n)) {
    ptr <- rust_result(ptr$line(args[[1]][k], args[[2]][k], args[[3]][k]))
  }
  reinsurer_panel(ptr = ptr)
}

#' @rdname reinsurer_panel
#' @export
panel_driver <- function(panel, by_year) {
  check_panel(panel)
  reinsurer_panel(ptr = rust_result(panel@ptr$driver(as.double(by_year))))
}

#' Save and load reinsurer panels as JSON
#'
#' `panel_to_json()` writes a [reinsurer_panel] as a versioned JSON
#' document: its reinsurers in panel order, its lines in the order given
#' and its driver ([panel_driver()]) if it has one, numbers bit for bit.
#' `panel_from_json()` reads it back to an equal panel, through the same
#' checks as [reinsurer_panel()], [panel_line()] and [panel_driver()]. To
#' keep a panel with its tower, use [tower_to_json_with_panel()].
#'
#' @param panel A [reinsurer_panel].
#' @param text A document written by `panel_to_json()`.
#' @returns `panel_to_json()`: a single string. `panel_from_json()`: a
#'   [reinsurer_panel].
#' @export
#' @examples
#' panel <- panel_line(reinsurer_panel(list(reinsurer("Re A", 0.02, 0.4, correlation = 0.2))),
#'                     "Re A", "5x5", 1)
#' text <- panel_to_json(panel)
#' identical(panel_to_json(panel_from_json(text)), text)
panel_to_json <- function(panel) {
  check_panel(panel)
  panel@ptr$to_json()
}

#' @rdname panel_to_json
#' @export
panel_from_json <- function(text) {
  reinsurer_panel(ptr = rust_result(ReinsurerPanel$from_json(as.character(text))))
}

check_panel <- function(panel) {
  if (!S7::S7_inherits(panel, reinsurer_panel)) {
    stop("panel must be a reinsurer_panel", call. = FALSE)
  }
}

check_panel_args <- function(panel, result) {
  check_panel(panel)
  if (!S7::S7_inherits(result, predictive_distribution)) {
    stop("result must be a predictive_distribution", call. = FALSE)
  }
}

#' @rdname reinsurer_panel
#' @export
apply_panel <- function(panel, result, seed = 0) {
  check_panel_args(panel, result)
  predictive_distribution(ptr = rust_result(panel@ptr$apply(result@ptr, as.double(seed))))
}

#' @rdname reinsurer_panel
#' @export
panel_by_reinsurer <- function(panel, result, seed = 0) {
  check_panel_args(panel, result)
  predictive_distribution(ptr = rust_result(panel@ptr$by_reinsurer(result@ptr, as.double(seed))))
}

#' @rdname reinsurer_panel
#' @export
apply_panel_term <- function(panel, result, n_years, seed = 0) {
  check_panel_args(panel, result)
  predictive_distribution(ptr = rust_result(
    panel@ptr$apply_term(result@ptr, as.double(n_years), as.double(seed))
  ))
}

#' @rdname reinsurer_panel
#' @export
panel_by_reinsurer_term <- function(panel, result, n_years, seed = 0) {
  check_panel_args(panel, result)
  predictive_distribution(ptr = rust_result(
    panel@ptr$by_reinsurer_term(result@ptr, as.double(n_years), as.double(seed))
  ))
}

#' Reinsurer default over a long payout
#'
#' A payout says how each layer's ceded loss from a year is paid over
#' settlement periods, so that a reinsurer can default part way through
#' (`docs/design/reinsurer-default.md`, decision (e)). `reinsurer_payout()`
#' gives every layer the same pattern; `payout_layer()` gives layers their
#' own; `apply_panel_payout()` gives a tower's one-year result after default
#' over the payout and `panel_by_reinsurer_payout()` each reinsurer's credit
#' loss, exposure and default, from the same draws.
#'
#' Period 1 is the year of the losses, and a pattern's `k`-th share is paid
#' in period `k`. A pattern is one or more finite, non-negative shares that
#' sum to 1 (to 1e-9); a layer with no pattern of its own pays as
#' `reinsurer_payout()`'s does, and patterns of different lengths are padded
#' with zeros to the longest, whose length is the number of periods.
#'
#' Period 1 draws exactly as [apply_panel()] does, from the year's rank.
#' Each later period draws its own systematic factor, an unconditional draw
#' from the year's stream that is independent of the year's loss (standard
#' normal under the default Gaussian factor), then one uniform per
#' reinsurer, so each reinsurer keeps its one-year probability of default in
#' each period it survives to and defaults by period `K` with probability
#' `1 - (1 - p)^K`; the wrong-way risk is in period 1 alone. A reinsurer pays
#' its shares in full in each period before it defaults. Defaulting in
#' period `k`, it owes what is unpaid on all its layers,
#' `E_k = sum over l of s_rl X_l T_lk`, with
#' `T_lk` the share of layer `l`'s pattern from period `k` on (`T_l1 = 1`).
#' Its collateral, untouched until then, covers part of it, and the credit
#' loss is `(1 - R) (E_k - C)^+`, split over its layers in proportion to
#' `s_rl X_l T_lk` and capped at each layer's ceded loss. A reinsurer
#' defaults at most once. With one period (every pattern `1`) the results
#' are [apply_panel()]'s and [panel_by_reinsurer()]'s with the same `seed`,
#' bit for bit.
#'
#' @param shares A pattern: a numeric vector of shares, one per settlement
#'   period, finite, non-negative and summing to 1. For `payout_layer()`
#'   with several layers, a list of patterns, one per layer.
#' @param payout A `reinsurer_payout`.
#' @param layer A layer's name, or several, each given a pattern once;
#'   whether a layer is in the tower is checked when the payout is applied.
#' @param panel A [reinsurer_panel].
#' @param result A tower's one-year result from [apply_tower()]; a term's
#'   paths are refused.
#' @param seed The default draws' seed, a non-negative whole number, as
#'   [apply_panel()]'s.
#' @param ptr Internal.
#' @returns `reinsurer_payout()` and `payout_layer()` a `reinsurer_payout`,
#'   with properties `shares`, `layers` (a named list of the layers' own
#'   patterns) and `periods`. `apply_panel_payout()` a
#'   [predictive_distribution] with [apply_panel()]'s components, the credit
#'   loss over all periods. `panel_by_reinsurer_payout()` a
#'   [predictive_distribution] with dimensions `kind` and `reinsurer`:
#'   `credit_loss` over all periods, `exposure`, what the reinsurer owes
#'   after collateral (`(E_k - C)^+` in the period `k` it defaults and
#'   `(E_1 - C)^+` if it never does), and `default`, 1 when it defaults in
#'   any period and 0 otherwise.
#' @seealso [reinsurer_panel()], [apply_panel()].
#' @export
#' @examples
#' # Property pays in the year; the casualty layer over four years.
#' payout <- payout_layer(reinsurer_payout(1), "casualty", c(0.1, 0.3, 0.4, 0.2))
#' payout@periods
#' years <- apply_tower(reinsurance_tower(list(xol_layer("10x10", 10, 10))), c(15, 30))
#' # Re A certainly defaults, in period 1, before paying anything.
#' panel <- panel_line(reinsurer_panel(list(reinsurer("Re A", 1, 0))), "Re A", "10x10", 1)
#' after <- apply_panel_payout(panel, years, reinsurer_payout(c(0.25, 0.75)), seed = 7)
#' marginal(after, list("credit_loss", "10x10"))@draws
#' draw_matrix(panel_by_reinsurer_payout(panel, years, reinsurer_payout(c(0.25, 0.75))))
reinsurer_payout <- S7::new_class(
  "reinsurer_payout",
  package = "prospicio",
  properties = list(
    ptr = S7::new_S3_class("ReinsurerPayout"),
    shares = S7::new_property(S7::class_double, getter = function(self) self@ptr$shares()),
    layers = S7::new_property(
      S7::class_list,
      getter = function(self) {
        stats::setNames(self@ptr$layer_patterns(), self@ptr$layer_names())
      }
    ),
    periods = S7::new_property(
      S7::class_integer,
      getter = function(self) as.integer(self@ptr$periods())
    )
  ),
  constructor = function(shares, ptr = NULL) {
    if (is.null(ptr)) {
      ptr <- rust_result(ReinsurerPayout$new(payout_shares(shares)))
    }
    S7::new_object(S7::S7_object(), ptr = ptr)
  }
)

S7::method(print, reinsurer_payout) <- function(x, ...) {
  cat(sprintf("<reinsurer_payout> %d period%s, every layer: %s\n", x@periods,
              if (x@periods == 1L) "" else "s", paste(format(x@shares), collapse = ", ")))
  layers <- x@layers
  for (l in names(layers)) {
    cat(sprintf("  %s: %s\n", l, paste(format(layers[[l]]), collapse = ", ")))
  }
  invisible(x)
}

# A payout pattern an R caller passed, as a double vector: a factor, a
# character or logical vector is refused rather than read as codes, a matrix
# or array is refused rather than flattened, NA and NaN are refused, and
# integers are coerced (knowledge/environment/r-binding-input-hazards.md).
payout_shares <- function(shares) {
  if (!is.numeric(shares) || is.object(shares) || anyNA(shares)) {
    stop("shares must be a numeric vector without NA or NaN", call. = FALSE)
  }
  if (!is.null(dim(shares))) {
    stop("shares must be a numeric vector, not a matrix or array", call. = FALSE)
  }
  as.double(shares)
}

check_payout <- function(payout) {
  if (!S7::S7_inherits(payout, reinsurer_payout)) {
    stop("payout must be a reinsurer_payout", call. = FALSE)
  }
}

#' @rdname reinsurer_payout
#' @export
payout_layer <- function(payout, layer, shares) {
  check_payout(payout)
  if (!is.character(layer) || !length(layer) || anyNA(layer)) {
    stop("layer must be one or more layer names", call. = FALSE)
  }
  if (length(layer) == 1L && !is.list(shares)) shares <- list(shares)
  if (!is.list(shares) || length(shares) != length(layer)) {
    stop("shares must be a pattern, or a list of patterns with one per layer", call. = FALSE)
  }
  ptr <- payout@ptr
  for (k in seq_along(layer)) {
    ptr <- rust_result(ptr$layer(layer[[k]], payout_shares(shares[[k]])))
  }
  reinsurer_payout(ptr = ptr)
}

#' @rdname reinsurer_payout
#' @export
apply_panel_payout <- function(panel, result, payout, seed = 0) {
  check_panel_args(panel, result)
  check_payout(payout)
  predictive_distribution(ptr = rust_result(
    panel@ptr$apply_payout(result@ptr, payout@ptr, as.double(seed))
  ))
}

#' @rdname reinsurer_payout
#' @export
panel_by_reinsurer_payout <- function(panel, result, payout, seed = 0) {
  check_panel_args(panel, result)
  check_payout(payout)
  predictive_distribution(ptr = rust_result(
    panel@ptr$by_reinsurer_payout(result@ptr, payout@ptr, as.double(seed))
  ))
}

# Checked arguments of the structural panel and the set-off: each refuses
# a value R would otherwise coerce into something else, rather than read it
# (knowledge/environment/r-binding-input-hazards.md): a factor (its level
# codes), a character or logical value where a number is due, a matrix or
# array (flattened by as.double()), NA and NaN, and a length other than
# one where one value is due. Integers are coerced to doubles.

# One number, as a double. Inf passes, for Rust to judge.
re_number <- function(x, arg) {
  if (!is.numeric(x) || is.object(x) || !is.null(dim(x)) || length(x) != 1L || is.na(x)) {
    stop(sprintf("%s must be a single number, not NA, NaN, a factor, a matrix or an array", arg),
         call. = FALSE)
  }
  as.double(x)
}

# A numeric vector without NA or NaN, as a double vector.
re_numbers <- function(x, arg) {
  if (!is.numeric(x) || is.object(x) || anyNA(x)) {
    stop(sprintf("%s must be a numeric vector without NA or NaN", arg), call. = FALSE)
  }
  if (!is.null(dim(x))) {
    stop(sprintf("%s must be a numeric vector, not a matrix or array", arg), call. = FALSE)
  }
  as.double(x)
}

# A single TRUE or FALSE, its names dropped: 1, "TRUE", NA or a vector is
# an error.
re_flag <- function(x, arg) {
  if (!is.logical(x) || !is.null(dim(x)) || length(x) != 1L || is.na(x)) {
    stop(sprintf("%s must be TRUE or FALSE", arg), call. = FALSE)
  }
  # Without its names: c(kind = re_flag(c(selected = TRUE))) would
  # otherwise name the flag "kind.selected".
  unname(x)
}

# A single name, not NA.
re_name <- function(x, arg) {
  if (!is.character(x) || !is.null(dim(x)) || length(x) != 1L || is.na(x)) {
    stop(sprintf("%s must be a single string", arg), call. = FALSE)
  }
  x
}

#' A reinsurer that fails on an industry loss
#'
#' A reinsurer for a [structural_panel()]: it owes `market_share` of the
#' industry's loss `L` in a year and defaults in that year exactly when
#' `market_share * L > capital`, with no random number drawn
#' (`docs/design/reinsurer-default-structural.md`). On default the cedant
#' recovers `recovery` of its uncollateralised exposure, or with
#' `pro_rata_estate = TRUE` the estate's pro-rata share
#' `min(recovery * capital / (market_share * L), 1)`, where `recovery` is
#' then one minus the bankruptcy haircut.
#'
#' Each argument is checked before it reaches Rust: `name` must be one
#' string, `market_share`, `capital`, `recovery` and `collateral` single
#' numbers (a factor, a character or logical value, a matrix, an array, NA
#' and NaN are refused, integers accepted) and `pro_rata_estate` `TRUE` or
#' `FALSE`.
#'
#' @param name Its name, unique on a panel.
#' @param market_share Its share of the industry's loss, in `[0, 1]`.
#' @param capital The capital that absorbs its industry loss: finite and
#'   non-negative.
#' @param recovery In `[0, 1]`: the share recovered on default, or with
#'   `pro_rata_estate` one minus the bankruptcy haircut.
#' @param collateral Collateral held against it, netted once across all its
#'   layers (and over a term used up across its years in default): finite
#'   and non-negative.
#' @param pro_rata_estate `TRUE` for the estate's pro-rata recovery, `FALSE`
#'   (the default) for the fixed `recovery`.
#' @param ptr Internal: an existing reinsurer to wrap.
#' @returns A `structural_reinsurer` object, with properties `name`,
#'   `market_share`, `capital`, `recovery`, `collateral` and
#'   `pro_rata_estate`.
#' @seealso [structural_panel()] to put structural reinsurers on a tower's
#'   layers; [reinsurer()] for one with a probability of default.
#' @export
#' @examples
#' r <- structural_reinsurer("Re A", 0.1, 50, 0.8, pro_rata_estate = TRUE)
#' r@market_share
#' r@pro_rata_estate
structural_reinsurer <- S7::new_class(
  "structural_reinsurer",
  package = "prospicio",
  properties = list(
    ptr = S7::new_S3_class("StructuralPanelReinsurer"),
    name = S7::new_property(S7::class_character, getter = function(self) self@ptr$name()),
    market_share = S7::new_property(S7::class_double, getter = function(self) self@ptr$market_share()),
    capital = S7::new_property(S7::class_double, getter = function(self) self@ptr$capital()),
    recovery = S7::new_property(S7::class_double, getter = function(self) self@ptr$recovery()),
    collateral = S7::new_property(S7::class_double, getter = function(self) self@ptr$collateral()),
    pro_rata_estate = S7::new_property(
      S7::class_logical, getter = function(self) self@ptr$pro_rata_estate()
    )
  ),
  constructor = function(name, market_share, capital, recovery, collateral = 0,
                         pro_rata_estate = FALSE, ptr = NULL) {
    if (is.null(ptr)) {
      ptr <- rust_result(StructuralPanelReinsurer$new(
        re_name(name, "name"), re_number(market_share, "market_share"),
        re_number(capital, "capital"), re_number(recovery, "recovery"),
        re_number(collateral, "collateral"), re_flag(pro_rata_estate, "pro_rata_estate")
      ))
    }
    S7::new_object(S7::S7_object(), ptr = ptr)
  }
)

S7::method(print, structural_reinsurer) <- function(x, ...) {
  cat(sprintf("<structural_reinsurer> %s: market share %s, capital %s, recovery %s, collateral %s, %s\n",
              x@name, format(x@market_share), format(x@capital), format(x@recovery),
              format(x@collateral),
              if (x@pro_rata_estate) "pro-rata estate" else "fixed recovery"))
  invisible(x)
}

#' Structural reinsurer default on a tower
#'
#' A structural panel holds reinsurers that fail when their share of an
#' industry loss exceeds their capital, and their signed lines on a tower
#' (`docs/design/reinsurer-default-structural.md`). `structural_panel()`
#' builds a panel with no lines; `structural_panel_line()` adds lines, each
#' a share of a layer's ceded loss; `apply_structural_panel()` gives a
#' tower's one-year result after default and
#' `structural_panel_by_reinsurer()` each reinsurer's credit loss, exposure
#' and default; `apply_structural_panel_term()` and
#' `structural_panel_by_reinsurer_term()` do the same over a term's paths
#' ([apply_tower_term()]).
#'
#' The lines, collateral, exposure and credit loss by layer are those of a
#' [reinsurer_panel()]: the lines of a layer the panel names must sum to 1
#' (to 1e-9), checked when the panel is applied, the exposure is
#' `E = sum over l of s_rl X_l`, and on default the cedant loses
#' `(1 - R) (E - C)^+`, split over the layers in proportion to the exposure
#' on each. Only who defaults, and with what recovery, differs: reinsurer
#' `r` defaults in a year exactly when `market_share * L > capital`, with
#' `L` the year's industry loss. Default needs no random numbers, so there
#' is no seed.
#'
#' Over a term a reinsurer that fails in a year stays in default for the
#' rest of the path, with the recovery of the year it failed in, and its
#' collateral is used up across its years in default, as over
#' [apply_panel_term()]. A term of one year gives `apply_structural_panel()`'s
#' values.
#'
#' `industry_loss` must be a numeric vector without NA, NaN or a `dim`
#' attribute, and `n_years` a single number; a factor, a character or
#' logical value, a matrix or an array is refused rather than coerced.
#'
#' @param reinsurers A list of [structural_reinsurer] objects with unique
#'   names.
#' @param panel A `structural_panel`.
#' @param reinsurer,layer,line The reinsurer's name, the layer's name and
#'   the line, in `(0, 1]`; equal lengths (or length 1, at least one), one
#'   line each.
#' @param result A tower's one-year result from [apply_tower()] (labelled
#'   or not), or for the term functions a term's paths from
#'   [apply_tower_term()].
#' @param industry_loss The industry's loss in each simulated year, finite
#'   and non-negative: one per year in the result's order, or over a term
#'   one per path-year, path-major (year `t` of path `j` at
#'   `(j - 1) * n_years + t`).
#' @param n_years The term's years; the result's years must be exactly 1 to
#'   `n_years`.
#' @param ptr Internal: an existing panel to wrap.
#' @returns `structural_panel()` and `structural_panel_line()`: a
#'   `structural_panel`, whose `reinsurers` property lists its
#'   [structural_reinsurer] objects and `reinsurer_names` property their
#'   names, in the order given. `apply_structural_panel()`: a
#'   [predictive_distribution] with the result's components, copied bit for
#'   bit, then `("credit_loss", <layer>)` and `("recovered", <layer>)` for
#'   every layer of the result and `("net_after_default", "retained")`, as
#'   [apply_panel()] gives, with `""` labels on a labelled result.
#'   `structural_panel_by_reinsurer()`: a [predictive_distribution] with
#'   dimensions `kind` and `reinsurer`: `("credit_loss", r)`,
#'   `("exposure", r)` (after collateral) and `("default", r)` (1 or 0) for
#'   every reinsurer. `apply_structural_panel_term()`: the term's components,
#'   then for each year in turn the components `apply_structural_panel()`
#'   adds, with the year as the last key.
#'   `structural_panel_by_reinsurer_term()`: dimensions `kind`, `reinsurer`
#'   and `year`, with `default` 1 in every year from the one the reinsurer
#'   defaults in.
#' @seealso [structural_reinsurer()], [reinsurer_panel()] for default drawn
#'   from probabilities.
#' @export
#' @examples
#' years <- apply_tower(reinsurance_tower(list(xol_layer("10 xs 10", 10, 10))), c(5, 25, 25))
#' panel <- structural_panel(list(structural_reinsurer("Re A", 0.1, 50, 0.25)))
#' panel <- structural_panel_line(panel, "Re A", "10 xs 10", 1)
#' # Re A fails in the third year only, where it owes 0.1 * 800 > 50.
#' after <- apply_structural_panel(panel, years, c(100, 100, 800))
#' marginal(after, list("credit_loss", "10 xs 10"))@draws
#' draw_matrix(structural_panel_by_reinsurer(panel, years, c(100, 100, 800)))
#' # Over a term: one path of two years, ceding 5 and then 10. Re B fails in
#' # year 1 and stays in default, recovering nothing.
#' term <- apply_tower_term(
#'   reinsurance_tower(list(xol_layer("10x10", 10, 10))),
#'   list(events_from_years(list(15)), events_from_years(list(25)))
#' )
#' panel_b <- structural_panel_line(
#'   structural_panel(list(structural_reinsurer("Re B", 0.1, 50, 0))), "Re B", "10x10", 1
#' )
#' after <- apply_structural_panel_term(panel_b, term, n_years = 2, industry_loss = c(600, 0))
#' marginal(after, list("credit_loss", "10x10", 2L))@draws
#' draw_matrix(structural_panel_by_reinsurer_term(panel_b, term, 2, c(600, 0)))
structural_panel <- S7::new_class(
  "structural_panel",
  package = "prospicio",
  properties = list(
    ptr = S7::new_S3_class("ReinsurerStructuralPanel"),
    reinsurer_names = S7::new_property(
      S7::class_character, getter = function(self) self@ptr$reinsurer_names()
    ),
    reinsurers = S7::new_property(
      S7::class_list,
      getter = function(self) {
        lapply(self@ptr$reinsurers(), function(p) structural_reinsurer(ptr = p))
      }
    )
  ),
  constructor = function(reinsurers, ptr = NULL) {
    if (is.null(ptr)) {
      if (S7::S7_inherits(reinsurers, structural_reinsurer)) reinsurers <- list(reinsurers)
      if (!is.list(reinsurers)) {
        stop("reinsurers must be a list of structural_reinsurer objects", call. = FALSE)
      }
      ptrs <- lapply(reinsurers, function(r) {
        if (!S7::S7_inherits(r, structural_reinsurer)) {
          stop("reinsurers must all be structural_reinsurer objects", call. = FALSE)
        }
        r@ptr
      })
      ptr <- rust_result(ReinsurerStructuralPanel$new(ptrs))
    }
    S7::new_object(S7::S7_object(), ptr = ptr)
  }
)

S7::method(print, structural_panel) <- function(x, ...) {
  cat(sprintf("<structural_panel> %s\n", paste(x@reinsurer_names, collapse = ", ")))
  invisible(x)
}

check_structural_panel <- function(panel) {
  if (!S7::S7_inherits(panel, structural_panel)) {
    stop("panel must be a structural_panel", call. = FALSE)
  }
}

check_structural_args <- function(panel, result) {
  check_structural_panel(panel)
  if (!S7::S7_inherits(result, predictive_distribution)) {
    stop("result must be a predictive_distribution", call. = FALSE)
  }
}

#' @rdname structural_panel
#' @export
structural_panel_line <- function(panel, reinsurer, layer, line) {
  check_structural_panel(panel)
  if (!is.character(reinsurer) || anyNA(reinsurer) || !is.null(dim(reinsurer))) {
    stop("reinsurer must be a character vector without NA", call. = FALSE)
  }
  if (!is.character(layer) || anyNA(layer) || !is.null(dim(layer))) {
    stop("layer must be a character vector without NA", call. = FALSE)
  }
  args <- list(reinsurer, layer, re_numbers(line, "line"))
  if (any(lengths(args) == 0L)) {
    stop("reinsurer, layer and line must each have at least one value", call. = FALSE)
  }
  n <- max(lengths(args))
  if (any(!lengths(args) %in% c(1L, n))) {
    stop("reinsurer, layer and line must have equal lengths or length 1", call. = FALSE)
  }
  args <- lapply(args, rep_len, n)
  ptr <- panel@ptr
  for (k in seq_len(n)) {
    ptr <- rust_result(ptr$line(args[[1]][k], args[[2]][k], args[[3]][k]))
  }
  structural_panel(ptr = ptr)
}

#' @rdname structural_panel
#' @export
apply_structural_panel <- function(panel, result, industry_loss) {
  check_structural_args(panel, result)
  predictive_distribution(ptr = rust_result(
    panel@ptr$apply(result@ptr, re_numbers(industry_loss, "industry_loss"))
  ))
}

#' @rdname structural_panel
#' @export
structural_panel_by_reinsurer <- function(panel, result, industry_loss) {
  check_structural_args(panel, result)
  predictive_distribution(ptr = rust_result(
    panel@ptr$by_reinsurer(result@ptr, re_numbers(industry_loss, "industry_loss"))
  ))
}

#' @rdname structural_panel
#' @export
apply_structural_panel_term <- function(panel, result, n_years, industry_loss) {
  check_structural_args(panel, result)
  predictive_distribution(ptr = rust_result(panel@ptr$apply_term(
    result@ptr, re_number(n_years, "n_years"), re_numbers(industry_loss, "industry_loss")
  )))
}

#' @rdname structural_panel
#' @export
structural_panel_by_reinsurer_term <- function(panel, result, n_years, industry_loss) {
  check_structural_args(panel, result)
  predictive_distribution(ptr = rust_result(panel@ptr$by_reinsurer_term(
    result@ptr, re_number(n_years, "n_years"), re_numbers(industry_loss, "industry_loss")
  )))
}

# Layer names and amounts of a named numeric vector: NULL is none.
named_amounts <- function(x, arg) {
  if (is.null(x)) return(list(layers = character(), amounts = double()))
  amounts <- re_numbers(x, arg)
  layers <- names(x)
  if (length(x) && (is.null(layers) || anyNA(layers))) {
    stop(sprintf("%s must be a numeric vector named by layer", arg), call. = FALSE)
  }
  list(layers = if (is.null(layers)) character() else layers, amounts = amounts)
}

#' Set-off of what a defaulted reinsurer is owed
#'
#' A set-off nets what the cedant owes a reinsurer that defaults against
#' what the reinsurer owes it (`docs/design/reinsurer-default.md`, decision
#' (c)). `panel_setoff()` builds one and `panel_with_setoff()` gives it to
#' a [reinsurer_panel]: every function that applies the panel then sets
#' off, and [panel_to_json()] saves it. A panel's set-off is its `setoff`
#' property (`NULL` without one).
#'
#' On layer `l` in a year the cedant owes the layer's reinsurers
#' `P_l = (U_l + RP_l + (W_l - D_l)^+ - K_l)^+` for the placed share, of
#' which reinsurer `r` is owed `s_rl P_l`: `U_l` is the premium still unpaid
#' (`unpaid_premiums`), `RP_l` the year's `("reinstatement_premium", l)`
#' (`reinstatement_premiums = TRUE`), `W_l` the year's `("swing_premium", l)`
#' (`swing_premiums = TRUE`) less `D_l` already paid (`swing_paid`), and
#' `K_l` the year's counted `("ceding_commission", l)`, `("brokerage", l)`,
#' `("profit_commission", l)` and `("no_claims_bonus", l)`. Each kind is
#' counted only when asked for; a component the result does not have counts
#' as 0, and a set-off never raises a credit loss. With
#' `scope = "per_layer"` each layer's debt is set off against that layer's
#' recovery alone; with `scope = "counterparty"` all of a reinsurer's debts
#' are set off against all its recoveries.
#'
#' Each flag must be `TRUE` or `FALSE`, `scope` one string, and
#' `unpaid_premiums` and `swing_paid` numeric vectors named by layer,
#' without NA, NaN or a `dim` attribute; anything else is refused rather
#' than coerced.
#'
#' @param scope `"per_layer"` or `"counterparty"`.
#' @param reinstatement_premiums,swing_premiums Whether to count each
#'   layer's reinstatement premium and swing premium as owed to the
#'   reinsurers.
#' @param ceding_commissions,brokerage,profit_commissions,no_claims_bonuses
#'   Whether to deduct each layer's ceding commission, brokerage, profit
#'   commission and no-claims bonus from what is owed.
#' @param unpaid_premiums `NULL`, or each layer's premium for its placed
#'   share still unpaid when a reinsurer defaults: a numeric vector named by
#'   layer, finite and non-negative, each layer once. Over a term it is owed
#'   in every year.
#' @param swing_paid `NULL`, or each swing-rated layer's premium already
#'   paid, named by layer as `unpaid_premiums`.
#' @param panel A [reinsurer_panel].
#' @param setoff A `panel_setoff`.
#' @param ptr Internal.
#' @returns `panel_setoff()`: a `panel_setoff`, with properties `scope`,
#'   `counts` (the kinds counted, in the fixed order
#'   `reinstatement_premium`, `swing_premium`, `ceding_commission`,
#'   `brokerage`, `profit_commission`, `no_claims_bonus`),
#'   `unpaid_premiums` and `swing_paid` (named numeric vectors, in the order
#'   given). `panel_with_setoff()`: the [reinsurer_panel] with the set-off.
#' @seealso [reinsurer_panel()], [panel_factor()].
#' @export
#' @examples
#' # A reinstatement at 100% of a premium of 4: a loss of 5 owes 2.
#' years <- apply_tower(reinsurance_tower(list(
#'   xol_layer("10x10", 10, 10, premium = 4, reinstatement_rates = 1)
#' )), 15)
#' panel <- panel_line(reinsurer_panel(list(reinsurer("Re A", 1, 0))), "Re A", "10x10", 1)
#' setoff <- panel_setoff(reinstatement_premiums = TRUE)
#' after <- apply_panel(panel_with_setoff(panel, setoff), years, seed = 7)
#' marginal(after, list("credit_loss", "10x10"))@draws
#' panel_setoff("counterparty", brokerage = TRUE, unpaid_premiums = c("10x10" = 2))
panel_setoff <- S7::new_class(
  "panel_setoff",
  package = "prospicio",
  properties = list(
    ptr = S7::new_S3_class("PanelSetoff"),
    scope = S7::new_property(S7::class_character, getter = function(self) self@ptr$scope()),
    counts = S7::new_property(S7::class_character, getter = function(self) self@ptr$counts()),
    unpaid_premiums = S7::new_property(
      S7::class_double,
      getter = function(self) stats::setNames(self@ptr$unpaid_amounts(), self@ptr$unpaid_layers())
    ),
    swing_paid = S7::new_property(
      S7::class_double,
      getter = function(self) stats::setNames(self@ptr$swing_amounts(), self@ptr$swing_layers())
    )
  ),
  constructor = function(scope = "per_layer", reinstatement_premiums = FALSE,
                         swing_premiums = FALSE, ceding_commissions = FALSE, brokerage = FALSE,
                         profit_commissions = FALSE, no_claims_bonuses = FALSE,
                         unpaid_premiums = NULL, swing_paid = NULL, ptr = NULL) {
    if (is.null(ptr)) {
      flags <- c(
        reinstatement_premium = re_flag(reinstatement_premiums, "reinstatement_premiums"),
        swing_premium = re_flag(swing_premiums, "swing_premiums"),
        ceding_commission = re_flag(ceding_commissions, "ceding_commissions"),
        brokerage = re_flag(brokerage, "brokerage"),
        profit_commission = re_flag(profit_commissions, "profit_commissions"),
        no_claims_bonus = re_flag(no_claims_bonuses, "no_claims_bonuses")
      )
      unpaid <- named_amounts(unpaid_premiums, "unpaid_premiums")
      swing <- named_amounts(swing_paid, "swing_paid")
      ptr <- rust_result(PanelSetoff$new(
        re_name(scope, "scope"), names(flags)[flags],
        unpaid$layers, unpaid$amounts, swing$layers, swing$amounts
      ))
    }
    S7::new_object(S7::S7_object(), ptr = ptr)
  }
)

S7::method(print, panel_setoff) <- function(x, ...) {
  counts <- x@counts
  cat(sprintf("<panel_setoff> %s, counting %s\n", x@scope,
              if (length(counts)) paste(counts, collapse = ", ") else "nothing"))
  for (what in c("unpaid_premiums", "swing_paid")) {
    v <- S7::prop(x, what)
    if (length(v)) {
      cat(sprintf("  %s: %s\n", what, paste(names(v), format(v), sep = " = ", collapse = ", ")))
    }
  }
  invisible(x)
}

#' @rdname panel_setoff
#' @export
panel_with_setoff <- function(panel, setoff) {
  check_panel(panel)
  if (!S7::S7_inherits(setoff, panel_setoff)) {
    stop("setoff must be a panel_setoff", call. = FALSE)
  }
  reinsurer_panel(ptr = rust_result(panel@ptr$setoff(setoff@ptr)))
}

#' The systematic factor of reinsurer default
#'
#' The factor behind a [reinsurer_panel]'s defaults
#' (`docs/design/reinsurer-default.md`, decisions (g) and (n)).
#' `panel_factor()` builds one and `panel_with_factor()` gives it to a
#' panel: every function that applies the panel then uses it, and
#' [panel_to_json()] saves a Student t or Clayton factor. A panel's factor
#' is its `factor` property, the Gaussian unless set.
#'
#' - `"gaussian"`: Vasicek's one-factor Gaussian model, without tail
#'   dependence; a panel with it draws exactly as one without a factor.
#' - `"student_t"`: the same model with the factor and the reinsurers' own
#'   terms divided by one chi-square mixing variable a year, a Student t
#'   copula with `df` degrees of freedom between the year's rank and each
#'   reinsurer with a correlation above 0. A small `df` (3 to 10) gives
#'   strong tail dependence.
#' - `"clayton"`: a Clayton copula with parameter `theta` between the
#'   year's rank and every reinsurer, so that defaults cluster in the worst
#'   years (upper tail dependence `2^(-1/theta)`); the reinsurers'
#'   correlations are not used.
#'
#' `kind` must be one string, and `df` or `theta` a single number given for
#' the kind that takes it and for no other; a factor, text, a logical
#' value, a matrix, NA and NaN are refused rather than coerced.
#'
#' @param kind `"gaussian"`, `"student_t"` or `"clayton"`.
#' @param df The Student t factor's degrees of freedom, finite and at least
#'   0.25.
#' @param theta The Clayton parameter, finite and at least
#'   `.Machine$double.xmin` (about 2.2e-308).
#' @param panel A [reinsurer_panel].
#' @param factor A `panel_factor`.
#' @param ptr Internal.
#' @returns `panel_factor()`: a `panel_factor`, with properties `kind`,
#'   `df` and `theta` (`NA` when the kind has none). `panel_with_factor()`:
#'   the [reinsurer_panel] with the factor.
#' @seealso [reinsurer_panel()], [panel_setoff()].
#' @export
#' @examples
#' f <- panel_factor("student_t", df = 4)
#' f@df
#' panel <- reinsurer_panel(list(reinsurer("Re A", 0.02, 0.4, correlation = 0.3)))
#' panel_with_factor(panel, panel_factor("clayton", theta = 2))@factor
panel_factor <- S7::new_class(
  "panel_factor",
  package = "prospicio",
  properties = list(
    ptr = S7::new_S3_class("PanelFactor"),
    kind = S7::new_property(S7::class_character, getter = function(self) self@ptr$kind()),
    df = S7::new_property(S7::class_double, getter = function(self) {
      x <- self@ptr$df()
      if (is.nan(x)) NA_real_ else x
    }),
    theta = S7::new_property(S7::class_double, getter = function(self) {
      x <- self@ptr$theta()
      if (is.nan(x)) NA_real_ else x
    })
  ),
  constructor = function(kind = "gaussian", df = NULL, theta = NULL, ptr = NULL) {
    if (is.null(ptr)) {
      kind <- re_name(kind, "kind")
      parameter <- switch(kind,
        gaussian = {
          if (!is.null(df) || !is.null(theta)) {
            stop("a gaussian factor takes neither df nor theta", call. = FALSE)
          }
          0
        },
        student_t = {
          if (!is.null(theta)) stop("a student_t factor takes df, not theta", call. = FALSE)
          if (is.null(df)) stop("a student_t factor needs df", call. = FALSE)
          re_number(df, "df")
        },
        clayton = {
          if (!is.null(df)) stop("a clayton factor takes theta, not df", call. = FALSE)
          if (is.null(theta)) stop("a clayton factor needs theta", call. = FALSE)
          re_number(theta, "theta")
        },
        stop(sprintf("kind must be \"gaussian\", \"student_t\" or \"clayton\", not \"%s\"", kind),
             call. = FALSE)
      )
      ptr <- rust_result(PanelFactor$new(kind, parameter))
    }
    S7::new_object(S7::S7_object(), ptr = ptr)
  }
)

S7::method(print, panel_factor) <- function(x, ...) {
  cat(switch(x@kind,
    student_t = sprintf("<panel_factor> student_t, df %s\n", format(x@df)),
    clayton = sprintf("<panel_factor> clayton, theta %s\n", format(x@theta)),
    "<panel_factor> gaussian\n"
  ))
  invisible(x)
}

#' @rdname panel_factor
#' @export
panel_with_factor <- function(panel, factor) {
  check_panel(panel)
  if (!S7::S7_inherits(factor, panel_factor)) {
    stop("factor must be a panel_factor", call. = FALSE)
  }
  reinsurer_panel(ptr = rust_result(panel@ptr$factor(factor@ptr)))
}
