### Aggregate and reinsurance

- `Panel::apply_payout` and `Panel::by_reinsurer_payout` apply reinsurer
  default part way through a long payout: a `Payout` gives each layer's
  ceded loss a settlement pattern (`Payout::new` for every layer,
  `Payout::layer` for one layer's own), and a reinsurer that first
  defaults in period `k` loses `(1 - R) (E_k - C)^+` on what it has not
  yet paid. Period 1 draws as `Panel::apply` does, with the wrong-way
  factor from the year's rank; each later period draws a fresh factor, so
  a reinsurer is in default by period `K` with probability
  `1 - (1 - p)^K`. A one-period payout gives `apply`'s result bit for
  bit. Python and R bindings to follow (#1227).
