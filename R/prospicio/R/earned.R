#' Earned exposure from policy dates
#'
#' Written, earned, unearned and in-force amounts of a table of policies,
#' by window and label. Each policy earns its amount (an exposure count, or
#' a premium) evenly over its term, from its effective date up to, and not
#' including, its expiration date.
#'
#' With `kind = "calendar"` a window holds what was written and earned in
#' it, and the unearned and in-force amounts at its end. With
#' `kind = "policy"` a window holds the policies written in it, with all
#' they earn; give `valuation` to see them as of a date.
#'
#' "At a window's end" and "as of a valuation date" mean the close of the
#' day before: a policy that expires on that date is still in force, and
#' one effective on it is not yet written.
#'
#' A mid-term change gives the policy a new full-term amount from a date;
#' it is written on that date, as the difference in full-term amounts for
#' the term still to run. A cancellation is written back on the last day in
#' force. So a calendar period's written amount can be negative, while a
#' policy period holds everything its policies wrote, net.
#'
#' A cancellation is pro rata unless the policy has a `short_rate`: then
#' the insurer keeps a share of the pro-rata unearned premium, as a fixed
#' penalty (a number in `[0, 1]`: 0.1 returns 90% of pro rata) or from a
#' [short_rate_table()] of the earned share by the share of the term
#' elapsed. The return written on the last day in force is the pro-rata
#' unearned premium less the share kept, which is earned that day. An audit
#' adjusts the premium on its date by a signed amount, written and earned at
#' once, so it is never unearned nor in force.
#'
#' `in_force_amount()` is the amount in force on each of some dates: the
#' full-term amounts, as they stand that day, of the policies effective on
#' or before it and not yet expired or cancelled.
#'
#' `calendar_windows()` gives the dates between calendar years, quarters
#' or months.
#'
#' @param effective,expiration The policies' effective and expiration
#'   dates: `Date`s, or character strings `"YYYY-MM-DD"`. The expiration is
#'   the first day the policy is not in force.
#' @param amount The full-term amount of each policy.
#' @param windows The dates the windows lie between, increasing; see
#'   `calendar_windows()`.
#' @param kind `"calendar"` or `"policy"`.
#' @param method `"daily"` (exact days), `"half_month"` (the half-month grid
#'   of the ratemaking exhibits) or `"twenty_fourths"` (the "15th of the
#'   month" rule: every policy date at mid-month).
#' @param valuation See the table as of this date; `NULL` for no cut-off.
#' @param label A label a policy; the table has a set of rows for each.
#' @param changes Mid-term changes: a data frame with columns `policy` (the
#'   position of the policy, from 1), `date` and `amount` (the full-term
#'   amount from that date); `NULL` for none. The policy is a number, not a
#'   factor or a label, and a missing or unknown column is an error.
#' @param cancellation A cancellation date a policy, the first day not in
#'   force, `NA` for a policy not cancelled; `NULL` for none.
#' @param short_rate A short-rate cancellation a policy: a numeric vector of
#'   penalties (`NA` for none), or a list with a penalty, a
#'   [short_rate_table()] or `NULL` for each policy. A policy with a short
#'   rate needs a `cancellation` date; `NULL` for none.
#' @param audits Audit adjustments: a data frame with columns `policy` (the
#'   position of the policy, from 1), `date` and `amount` (signed); `NULL`
#'   for none. As for `changes`, the policy is a number and the columns are
#'   exactly these.
#' @param at Dates at which to take the in-force amount.
#' @param first_year,last_year The first and last calendar year.
#' @param by `"year"`, `"quarter"` or `"month"`.
#' @returns `earned_exposure()`: a data frame with columns `label`, `from`,
#'   `to` (`Date`s), `written`, `earned`, `unearned` and `in_force`, one row
#'   a label and window. `in_force_amount()`: a numeric vector, one value a
#'   date. `calendar_windows()`: a `Date` vector, one more than there are
#'   windows.
#' @export
#' @examples
#' # Werner and Modlin's six annual policies, a quarter apart.
#' effective <- as.Date(c("2010-10-01", "2011-01-01", "2011-04-01",
#'                        "2011-07-01", "2011-10-01", "2012-01-01"))
#' expiration <- seq(effective[1], by = "quarter", length.out = 10)[5:10]
#' years <- calendar_windows(2010, 2012)
#' earned_exposure(effective, expiration, rep(1, 6), years, method = "half_month")
#'
#' # The fourth policy cancelled after nine months.
#' earned_exposure(effective, expiration, rep(1, 6), years, method = "half_month",
#'                 cancellation = c(NA, NA, NA, "2012-04-01", NA, NA))$written
#'
#' # The same cancellation short rate, keeping 10% of the unearned premium.
#' earned_exposure(effective, expiration, rep(1, 6), years, method = "half_month",
#'                 cancellation = c(NA, NA, NA, "2012-04-01", NA, NA),
#'                 short_rate = c(NA, NA, NA, 0.1, NA, NA))$written
#'
#' # A deposit premium of 1,000 for 2023, audited at 1,150 in March 2024.
#' earned_exposure("2023-01-01", "2024-01-01", 1000, calendar_windows(2023, 2024),
#'                 audits = data.frame(policy = 1, date = "2024-03-15", amount = 150))$earned
#'
#' in_force_amount(effective, expiration, rep(1, 6), c("2011-01-01", "2011-06-15"))
earned_exposure <- function(effective, expiration, amount, windows, kind = "calendar",
                            method = "daily", valuation = NULL, label = NULL,
                            changes = NULL, cancellation = NULL, short_rate = NULL,
                            audits = NULL) {
  ch <- earned_changes(changes, "changes")
  sr <- earned_short_rates(short_rate, length(amount))
  au <- earned_changes(audits, "audits")
  r <- rust_result(earned_exposure_rust(
    iso_dates(effective), iso_dates(expiration), as.double(amount), iso_dates(windows),
    kind, method, if (is.null(valuation)) "" else iso_dates(valuation),
    if (is.null(label)) character() else as.character(label),
    ch$policy, ch$date, ch$amount, earned_cancellation(cancellation),
    sr$penalty, sr$elapsed, sr$earned, au$policy, au$date, au$amount
  ))
  data.frame(label = r$label, from = as.Date(r$from), to = as.Date(r$to),
             written = r$written, earned = r$earned, unearned = r$unearned,
             in_force = r$in_force)
}

#' @rdname earned_exposure
#' @export
in_force_amount <- function(effective, expiration, amount, at, changes = NULL,
                            cancellation = NULL) {
  ch <- earned_changes(changes, "changes")
  rust_result(in_force_amount_rust(
    iso_dates(effective), iso_dates(expiration), as.double(amount), iso_dates(at),
    ch$policy, ch$date, ch$amount, earned_cancellation(cancellation)
  ))
}

#' @rdname earned_exposure
#' @export
calendar_windows <- function(first_year, last_year, by = "year") {
  as.Date(rust_result(calendar_windows_rust(as.double(first_year), as.double(last_year), by)))
}

# Dates as "YYYY-MM-DD": Dates are formatted, strings pass as they are, so
# that the core reports one that is not a date.
iso_dates <- function(x) {
  if (inherits(x, "Date") || inherits(x, "POSIXt")) format(as.Date(x), "%Y-%m-%d") else as.character(x)
}

# The columns of the changes or the audits (`what`), empty for none. The
# policy is a position, so a factor (whose codes are not its labels), text or
# NA is refused, as is a missing or unknown column.
earned_changes <- function(changes, what) {
  if (is.null(changes)) {
    return(list(policy = numeric(), date = character(), amount = numeric()))
  }
  columns <- c("policy", "date", "amount")
  if (!is.data.frame(changes)) {
    stop(sprintf("%s must be a data frame with the columns policy, date and amount", what),
         call. = FALSE)
  }
  missing <- setdiff(columns, names(changes))
  unknown <- setdiff(names(changes), columns)
  if (length(missing) || length(unknown)) {
    stop(sprintf("%s must have the columns policy, date and amount%s%s", what,
                 if (length(missing)) paste0("; missing: ", paste(missing, collapse = ", ")) else "",
                 if (length(unknown)) paste0("; unknown: ", paste(unknown, collapse = ", ")) else ""),
         call. = FALSE)
  }
  if (!is.numeric(changes$policy)) {
    stop(sprintf("the %s' policy must be the position of the policy (a number, from 1), not %s",
                 what, class(changes$policy)[1]), call. = FALSE)
  }
  if (anyNA(changes$policy)) {
    stop(sprintf("the %s' policy has a missing value", what), call. = FALSE)
  }
  if (!is.numeric(changes$amount)) {
    stop(sprintf("the %s' amount must be numeric, not %s", what, class(changes$amount)[1]),
         call. = FALSE)
  }
  list(policy = as.double(changes$policy), date = iso_dates(changes$date),
       amount = as.double(changes$amount))
}

# A short-rate table's knots as doubles: integer storage is fine, text, a
# factor or NA is not.
table_knots <- function(x, name) {
  if (!is.numeric(x) || anyNA(x)) {
    stop(sprintf("a short_rate_table's %s knots must be numbers without NA", name), call. = FALSE)
  }
  as.double(x)
}

# Cancellation dates as strings, "" for a policy not cancelled.
earned_cancellation <- function(cancellation) {
  if (is.null(cancellation)) {
    return(character())
  }
  out <- iso_dates(cancellation)
  out[is.na(out)] <- ""
  out
}

# Each policy's short rate as the penalty (NaN for none or a table) and the
# table's knots (empty for none or a penalty), for the core.
earned_short_rates <- function(short_rate, n) {
  if (is.null(short_rate)) {
    return(list(penalty = double(), elapsed = list(), earned = list()))
  }
  if (length(short_rate) != n) {
    stop(sprintf("short_rate has %d entries for %d policies", length(short_rate), n), call. = FALSE)
  }
  items <- if (is.list(short_rate) && !inherits(short_rate, "short_rate_table")) {
    short_rate
  } else {
    as.list(short_rate)
  }
  penalty <- rep(NaN, n)
  elapsed <- rep(list(double()), n)
  earned <- rep(list(double()), n)
  for (k in seq_len(n)) {
    item <- items[[k]]
    if (is.null(item) || (is.atomic(item) && length(item) == 1 && is.na(item))) {
      next
    }
    if (inherits(item, "short_rate_table")) {
      elapsed[[k]] <- table_knots(item$elapsed, "elapsed")
      earned[[k]] <- table_knots(item$earned, "earned")
    } else if (is.numeric(item) && length(item) == 1) {
      penalty[k] <- as.double(item)
    } else {
      stop("a short rate must be a penalty (a number), a short_rate_table() or NULL", call. = FALSE)
    }
  }
  list(penalty = penalty, elapsed = elapsed, earned = earned)
}

#' Short-rate table and short-rate shares
#'
#' A short-rate cancellation keeps more than the pro-rata premium. A
#' short-rate table gives the earned share of the term by the share of the
#' term elapsed, as a bureau or a company files it: knots
#' `(elapsed, earned)`, both shares of the term, read by linear
#' interpolation. The first knot is at `elapsed = 0` and the last at
#' `(1, 1)`; the elapsed shares increase, the earned shares do not
#' decrease, and every earned share is at least its elapsed share (a short
#' rate never earns less than pro rata). No bureau's table is shipped: the
#' caller supplies one.
#'
#' `short_rate_table()` checks and returns the table, for the `short_rate`
#' argument of [earned_exposure()]. `short_rate_earned_share()` is its
#' earned share at given shares of the term elapsed (clamped to `[0, 1]`).
#' `short_rate_retained()` is the share of the pro-rata unearned premium the
#' insurer keeps when `elapsed` of the term has run: a fixed penalty is that
#' share whenever, and a table earning `s` at `elapsed = t` keeps
#' `(s - t) / (1 - t)`; at the end of the term nothing is unearned and it is
#' 0.
#'
#' @param elapsed,earned The knots: the shares of the term elapsed and the
#'   share earned by then. For the two other functions, `elapsed` is the
#'   share of the term elapsed at which to read.
#' @param table A `short_rate_table()`.
#' @param short_rate A penalty (a number in `[0, 1]`) or a
#'   `short_rate_table()`.
#' @returns `short_rate_table()`: a list of class `short_rate_table` with
#'   `elapsed` and `earned`. The others: a numeric vector, one value an
#'   `elapsed`.
#' @seealso [earned_exposure()]
#' @export
#' @examples
#' # A minimum of 10% earned at once, rising to the full premium.
#' table <- short_rate_table(c(0, 0.5, 1), c(0.1, 0.6, 1))
#' short_rate_earned_share(table, 0.25)
#' short_rate_retained(table, 0.25)
#' short_rate_retained(0.1, 0.3)
short_rate_table <- function(elapsed, earned) {
  knots <- rust_result(short_rate_table_rust(as.double(elapsed), as.double(earned)))
  structure(list(elapsed = knots$elapsed, earned = knots$earned), class = "short_rate_table")
}

#' @rdname short_rate_table
#' @export
short_rate_earned_share <- function(table, elapsed) {
  rust_result(short_rate_earned_share_rust(table_knots(table$elapsed, "elapsed"),
                                           table_knots(table$earned, "earned"),
                                           as.double(elapsed)))
}

#' @rdname short_rate_table
#' @export
short_rate_retained <- function(short_rate, elapsed) {
  if (inherits(short_rate, "short_rate_table")) {
    rust_result(short_rate_retained_rust(NaN, table_knots(short_rate$elapsed, "elapsed"),
                                         table_knots(short_rate$earned, "earned"),
                                         as.double(elapsed)))
  } else {
    rust_result(short_rate_retained_rust(as.double(short_rate), double(), double(),
                                         as.double(elapsed)))
  }
}
