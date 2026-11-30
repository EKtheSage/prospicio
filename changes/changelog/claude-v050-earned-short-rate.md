### Pricing

- Short-rate cancellations and audit premium adjustments in
  `prospicio_pricing::earned`: `Policy::cancelled_short_rate` keeps a
  penalty share of the pro-rata unearned premium (`ShortRate::Penalty`)
  or reads a caller's short-rate table (`ShortRate::Table`,
  `ShortRateTable`), earned on the last day in force, and
  `Policy::audited` books an audit adjustment written and earned on its
  date; `earned_exposure`, `earned_between` and `unearned_at` carry both,
  and unearned premium still rolls forward as opening plus written less
  earned (#1216).
