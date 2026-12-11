### Breaking changes

- Rust: `DealRun::patterns` returns `Result<DealRun>` and refuses patterns
  that `MonthlyPatterns::new` would refuse (empty, of different lengths,
  or holding a value that is not finite), so a run built from a
  `MonthlyPatterns` struct literal can no longer write a document that
  `DealRun::from_json` refuses (#1328). Python and R are unchanged.

### Pricing

- `PaymentPattern::new` keeps shares that already sum to 1 within `1e-12`
  as given, so a pattern rebuilt from its own `times()` and `shares()`
  equals it bit for bit; other shares are still divided by their sum
  (#1327).
