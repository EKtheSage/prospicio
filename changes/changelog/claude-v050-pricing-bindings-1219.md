### Pricing

- Python and R bindings for the large deductible and dividend plans and for
  short-rate cancellations and audit adjustments (#1219). Python:
  `DeductiblePlan` with `quote` giving a `DeductibleQuote`, `DividendPlan`
  with `evaluate` and `balance` giving a `DividendResult`, `ShortRate` and
  `ShortRateTable`, and the `short_rate` and `audits` arguments of
  `earned_exposure`. R: `deductible_quote()`, `dividend_evaluate()`,
  `dividend_balance()`, `dividend_paid()`, `short_rate_table()`,
  `short_rate_earned_share()`, `short_rate_retained()`, and the same two
  arguments of `earned_exposure()`.
- `DividendPlan::balance` accepts a target net premium within a few ulps of
  either bound (`100 * (1 - 0.07)` against `100 - 0.07 * 100`), and
  `DividendPlan::dividend` gives NaN for a NaN loss or threshold instead of
  the flat dividend (#1230).
- Python's `DividendPlan.dividend` and R's `dividend_paid()` refuse a loss
  or a threshold that is NA, NaN or infinite, which read as no sliding
  dividend and paid the flat one; a short-rate table whose knots are stored
  as integers is read as the same table in R, not dropped (#1230).

### Breaking changes

- R `earned_exposure()` and `in_force_amount()` refuse a `changes` (or
  `audits`) argument that is not a data frame with exactly the columns
  `policy`, `date` and `amount`, or whose `policy` is a factor, text or NA:
  a factor's level codes booked a change to the wrong policy, and a
  misnamed column was ignored (#1230).
