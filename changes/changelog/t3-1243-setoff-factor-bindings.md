### Aggregate and reinsurance

- Python, R and JavaScript bindings for the set-off and the default factor
  of a reinsurer panel (#1243, #1265). Python: `prospicio.reinsurance.Setoff`
  (`per_layer()`, `counterparty()`, `with_reinstatement_premium()`,
  `with_swing_premium()`, `with_ceding_commissions()`, `with_brokerage()`,
  `with_profit_commissions()`, `with_no_claims_bonuses()`,
  `with_unpaid_premium(layer, amount)`, `with_swing_paid(layer, amount)`,
  getters `scope`, `counts`, `unpaid_premiums` and `swing_paid`) and
  `DefaultFactor` (`gaussian()`, `student_t(df)`, `clayton(theta)`, getters
  `kind`, `df` and `theta`), with `Panel.with_setoff`, `Panel.setoff`,
  `Panel.with_factor` and `Panel.factor_model`; amounts, `df` and `theta`
  refuse a `bool`, text and bytes. R: `panel_setoff()`,
  `panel_with_setoff()`, `panel_factor()` and `panel_with_factor()`, and a
  panel's `setoff` and `factor` properties, refusing rather than coercing
  what is not a number, a flag or a name. JavaScript: `Setoff`,
  `DefaultFactor` and `Payout`, with `Panel.withSetoff`, `setoff`,
  `withFactor`, `factor`, `applyPayout` and `byReinsurerPayout`. The core
  gains read-only accessors `Setoff::is_counterparty`, `counted_kinds`,
  `unpaid_premiums`, `paid_swing_premiums` and `Panel::setoff_model`.
- `StructuralPanel`'s Python loss methods refuse an industry loss that is
  a mapping, a set or an iterator even when it also claims to be a
  `Sequence` or is a NumPy array (a `dict` subclass was read by its keys,
  a self-iterating `UserList` or `ndarray` subclass used up), a follow-up
  to #1258.
