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
