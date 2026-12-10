### Aggregate and reinsurance

- Attritional losses by class of business: `attritional_losses(classes,
  copula, n_sims, seed)` in the new `prospicio_aggregate::attritional`
  simulates one labelled column per class, each class (`AttritionalClass`)
  a name, a premium and the distribution of its loss ratio, the classes
  joined by an optional copula. The draws are those of `copula::simulate`
  on the loss ratios scaled by the premiums, bit for bit; without a copula
  the classes are independent. The result is an event set's aggregate part
  (`EventSet::with_aggregate_part`), with the classes, the copula's
  document (the new provided method `Copula::document`, `None` for a
  copula without one, which is recorded by its dimension), the random
  number seed and an input hash in its provenance.
  Python `aggregate.attritional_losses(names, premiums, loss_ratios,
  n_sims, seed, copula=None)` and R `attritional_losses()` (#1344).

### Pricing

- A paid pattern by class of business for the cash-flow engine:
  `PatternDraws::from_classes(losses, dim, patterns, fallback_weights)`
  gives each simulation the average of the class patterns weighted by its
  class losses, which is exact because payments are linear in the losses,
  for `CashflowTerms::run_with_patterns`; a simulation with no loss takes
  the fallback weights. Only the ratios of the losses and of the weights
  count, so a total too large for a number still blends, and each month
  of a blend lies between the class patterns it averages. Python
  `pricing.paid_patterns_by_class` and R `paid_patterns_by_class()` return
  the rows for `paid_patterns` (#1344).
