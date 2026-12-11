### Aggregate and reinsurance

- Occurrence ids on event sets (#1383, #1406): `EventSet::with_occurrence_ids` makes
  the losses of a year with one id one occurrence, a storm across two
  classes say. Every layer of `Tower::apply` on the loss basis (and the
  term, timeline and `ceded_events` paths) reads the occurrence's total and
  splits its cession back pro rata, so ceded and net by label add up to the
  totals; a surplus reads each risk. `maxima`, `Layer::trial_statistics`,
  the frontier's per-occurrence path and `CatBond::apply_events` read
  occurrence totals. Ids are carried by `permute`, `slice`, `filter` and
  `term_years`, joined by `merge`, renumbered by `contract_years` and
  dropped by the hours clause. A set without a shared id gives today's
  results bit for bit.
- `YearLossTable::with_occurrence_ids`, `UnitEventLossTables::simulate`
  (the rolled table's draws split by unit pro rata to their means) and
  `per_risk_inuring_events` (a per-risk layer with an event limit on risks
  grouped by occurrence id, labels kept for the cat stage).
- The event set document (`risk_rs.event_set`) is version 3 and the year
  loss table document (`risk_rs.year_loss_table`) version 2 when they hold
  occurrence ids; without ids they are written as before, at versions 2 and
  1, and older documents still read.
- Python: `EventSet.with_occurrence_ids`, `occurrence_ids`,
  `occurrence_counts`, `occurrence_losses`, `occurrence_ids=` on
  `EventSet.from_long`, `EventSet.from_ylt` and `ylt_to_json` (and returned
  by `ylt_from_json`), `read_ylt(occurrence=)`,
  `UnitEventLossTables.simulate` and
  `reinsurance.per_risk_inuring_events`. R: `with_occurrence_ids()`,
  `occurrence_ids()`, `occurrence_counts()`, `occurrence_losses()`,
  `occurrence_ids =` on `event_set_from_long()`, `event_set_from_ylt()` and
  `ylt_to_json()`, `read_ylt(occurrence =)`, `simulate_elt()` on unit tables
  and `per_risk_inuring_events()`.
