### Pricing

- `PaymentPattern::new` keeps shares that already sum to 1 within `1e-12`
  as given, so a pattern rebuilt from its own `times()` and `shares()`
  equals it bit for bit; other shares are still divided by their sum
  (#1327).
