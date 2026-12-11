### Aggregate and reinsurance

- Event loss tables and year loss tables save and reload as versioned JSON
  documents, every number bit for bit: `EventLossTable::to_json` and
  `from_json` (`risk_rs.event_loss_table`), `UnitEventLossTables::to_json`
  and `from_json` (`risk_rs.unit_event_loss_tables`, the long table) and
  `YearLossTable::to_json` and `from_json` (`risk_rs.year_loss_table`, with
  the slots, times, labels and source hash when set), each at format
  version 1. A loaded table is rebuilt through its constructor, so a
  document it refuses is refused with its message. `EventLossTable` now
  keeps the independent and correlated standard deviations as given, so
  two tables with the same sums split differently are no longer equal.
  Python `EventLossTable.to_json` and `from_json`, the same on
  `UnitEventLossTables`, and `aggregate.ylt_to_json` and `ylt_from_json`
  (the arguments of `EventSet.from_ylt`); R `elt_to_json()`,
  `elt_from_json()`, `ylt_to_json()` and `ylt_from_json()`, and
  `unit_event_loss_tables()` now keeps its long table as `columns` (#1319).
