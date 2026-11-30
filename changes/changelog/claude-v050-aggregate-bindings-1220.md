### Aggregate and reinsurance

- Python and R: a reinsurer panel saves to JSON and books its bad debt on
  the P&L ledger. Python `Panel.to_json` and `Panel.from_json` (panels
  also pickle), `Tower.to_json_with_panel` and `Tower.from_json_with_panel`
  (a `(Tower, Panel or None)` pair), and `Book(..., panel=)`; R
  `panel_to_json()`, `panel_from_json()`, `tower_to_json_with_panel()`,
  `tower_from_json_with_panel()` (`list(tower, panel)`, the panel `NULL`
  when the document has none) and `pnl_book(panel = )`. A book with a
  panel books the `reinsurance bad debt` row on the consolidated, walk and
  peel faces of its ledger, and refuses a panel with a driver, a ledger
  without a tower and the occurrence ledgers, as Rust does (#1220, #1229).
