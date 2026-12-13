### Aggregate and reinsurance

- Occurrence ids on event sets (#1383, #1406, #1449): `EventSet::with_occurrence_ids` makes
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
  `EventSet.from_long`, `EventSet.from_ylt` and `ylt_to_json` (returned by
  `ylt_from_json` only for tables with occurrence ids), `read_ylt(occurrence=)`,
  `UnitEventLossTables.simulate` and
  `reinsurance.per_risk_inuring_events`. R: `with_occurrence_ids()`,
  `occurrence_ids()`, `occurrence_counts()`, `occurrence_losses()`,
  `occurrence_ids =` on `event_set_from_long()`, `event_set_from_ylt()` and
  `ylt_to_json()`, `read_ylt(occurrence =)`, `simulate_elt()` on unit tables
  and `per_risk_inuring_events()`.
- Python and R check decimal occurrence ids before rounding and R uses
  factor labels as ids. The new event-set path bounds recoveries even
  when the losses differ greatly in size (#1383, #1415).
- Weight written and earned schedules by class premium with
  `MonthlyPatterns::from_classes` or `premium_patterns_by_class` in Python
  and R. Written, earned and paid class schedules also accept monthly
  increments (#1394, #1420).
- Price the investor's position after outwards cover in each simulation.
  `Tower::investor_columns` deducts deposits and paid reinstatements,
  keeps the retained loss and credits commissions. `CashflowTerms::run_deal`
  uses each simulation's premium for collateral and monthly flows.
  Use `DealRun.from_outwards` in Python, `deal_run_from_outwards()` in R
  or `PRO.CAP.TOWER.INVESTOR` in Excel (#1384, #1424).
- Discount deal and portfolio cash flows with a market curve or an
  individual monthly path for each simulation. Python and R accept
  monthly ESG scenarios directly (#1396, #1428).
- Save and reopen event sets as Arrow IPC files in Rust, Python and R.
  Empty years, individual losses, labels, occurrence ids, aggregate
  amounts and the original run record are retained (#1389, #1431).
- R prints all digits of an event set's random number key. When importing
  years from JSON or Arrow IPC, `x@seed` returns a decimal string from
  2^53 upwards and remains numeric for smaller values (#1389, #1442).

### Bindings

- JavaScript: occurrence ids on event sets (#1383, #1407).
  `EventSet.withOccurrenceIds(ids)` makes the losses of a year with one id
  one occurrence, a storm across two classes say, so that `Tower.apply`
  reads the occurrence's total and splits its cession back pro rata, as
  the core does; `null` or `undefined` is a loss of its own, and an id is
  a whole number from 0 to `Number.MAX_SAFE_INTEGER`. With it the
  `hasOccurrenceIds` getter, `occurrenceIds(year)` and
  `occurrenceCounts()`.

### Excel

- Occurrence ids in the year loss tables on the sheet (#1383, #1408): a last,
  optional `occurrence_ids` column on `PRO.CAP.YLT.STATS`,
  `PRO.CAP.YLT.OEP` and `PRO.CAP.TOWER.APPLY`. Losses of one year with the
  same id are one occurrence, a storm across two classes say: the largest
  occurrence, the OEP and the occurrence PMLs read occurrence totals, the
  occurrences are counted once, and a tower's layers read the occurrence's
  total and split their recovery back pro rata. A blank cell is a loss that
  is its own occurrence; the ids are whole numbers below 2^53, read as
  given, and cannot go with an hours clause. Without the column, or
  without a shared id, every result is as before, bit for bit.
- Direct Rust calls to `ylt_stats`, `ylt_oep` and `tower_apply` accept
  omitted trailing arguments, including the new occurrence column.
  Excel formulas keep their existing results (#1383, #1443).

### Distributions and probability

- Python and R can read and write predictive distributions as Arrow IPC
  files. R also reads and writes JSON for predictive distributions and
  event sets. Reopening a run preserves its provenance. R uses decimal
  strings for large integer keys so that adjacent identifiers remain
  separately selectable (#1389, #1431).
