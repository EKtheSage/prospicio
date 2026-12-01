### Aggregate and reinsurance

- Python and R: a reinsurer panel saves to JSON and books its bad debt on
  the P&L ledger. Python `Panel.to_json` and `Panel.from_json` (panels
  also pickle), `Tower.to_json_with_panel` and `Tower.from_json_with_panel`
  (a `(Tower, Panel or None)` pair), and `Book(..., panel=)`; R
  `panel_to_json()`, `panel_from_json()`, `tower_to_json_with_panel()`,
  `tower_from_json_with_panel()` (`list(tower, panel)`, the panel `NULL`
  when the document has none) and `pnl_book(panel = )`; in both, a
  `"panel": null` reads as no panel. A book with a panel books its bad
  debt as Rust does (#1226): one `reinsurance bad debt` row on the
  consolidated face, and a `<cover> bad debt` leg in each placed cover's
  group on a walk or a peel, the legs summing to the consolidated row.
  `occurrence_ledger` (R `book_occurrence_ledger()`) takes a panel whose
  lines are the same on every occurrence layer, and the stitched
  `occurrence_peel` (R `book_occurrence_peel()`) one whose bad debt is a
  fixed multiple of each layer's recovery; a panel with a driver or
  without a tower is refused (#1220, #1229).

### Breaking changes

- R: `book_occurrence_ledger()` refuses a retrospectively rated
  `pnl_book(retro = )` with "a retrospectively rated book buys no cover
  here", as `book_occurrence_peel()` and Rust do; it used to drop the
  retro and book the occurrence covers on a fixed premium (#1229).
