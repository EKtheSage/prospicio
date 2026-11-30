### Pricing

- `retro::DeductiblePlan` prices a large deductible policy with a
  per-occurrence deductible and an aggregate limit from a Table L: the
  insurer's per-occurrence and aggregate excess, the insured's expected
  reimbursement, the premium with a loss conversion factor, tax multiplier
  and uncollectible loading, and the insured's expected cost.
  `retro::DividendPlan` gives a participating policy's expected dividend
  (flat, sliding and capped) from the savings, and balances its threshold
  to a target net premium. Not yet bound in Python or R (#1214).
