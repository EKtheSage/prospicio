### Aggregate and reinsurance

- `Panel::setoff` with a `Setoff` sets what the cedant owes a defaulted
  reinsurer off against what the reinsurer owes it, in every method that
  applies the panel (`apply`, `apply_term`, `apply_payout` and their
  `by_reinsurer` forms). On each layer the cedant owes
  `(U + RP + (W - D)^+ - K)^+`: premium given as unpaid
  (`Setoff::unpaid_premium`), the year's reinstatement and swing-rated
  premiums less a swing premium already paid (`swing_paid`), less the
  ceding commission, brokerage, profit commission and no-claims bonus,
  each read from the tower's result only when counted.
  `Setoff::per_layer()` sets each layer's debt off against that layer's
  recovery, and `Setoff::counterparty()` all of a reinsurer's debts
  against all its recoveries, before the collateral. A set-off never
  raises a credit loss, and no layer loses more than it ceded. Over a
  term each year sets off its own debts; over a long payout only a
  default in period 1 does.
- A panel with a set-off is written at panel format version 2, and a
  tower's document carrying one at version 12, so that an older reader
  refuses it; documents without a set-off are unchanged (1 and 11).
- The P&L ledger (`Book::panel`) refuses a panel with a set-off, since
  its bad debt reads no premiums.
- Python and R bindings for `Setoff` to follow.
