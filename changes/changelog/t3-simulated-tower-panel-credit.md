### Excel

- Simulated-year reinsurance towers and counterparty `Panel` default on
  the sheet (#1223, #1281): `PRO.CAP.TOWER.APPLY` (annual gross losses or a YLT
  through `Tower::apply_annual` / `Tower::apply`), `PRO.CAP.TOWER.SIM`
  (asynchronous `simulate_events` + `Tower::apply` with explicit `seed`),
  `PRO.CAP.PANEL.APPLY` (`Panel::apply`: credit loss, net recovery and net
  after default by layer) and `PRO.CAP.PANEL.REINSURERS`
  (`Panel::by_reinsurer`: per-reinsurer credit loss, exposure after
  collateral and default indicator). Results spill as a year-by-year table
  (`Year`, `Gross`, `ceded:<layer>`, `Net`, ...) that chains directly into
  the panel functions with no handles, or as a component summary exhibit
  (mean, SD, CV, min, max, VaR and TVaR). Both worksheet tables and
  `Tower`/`Panel` JSON documents are supported, along with optional
  wrong-way drivers and `gaussian`, `student_t` and `clayton` default
  factors. Existing grid tower formulas (`PRO.PRC.TOWER.PRICE`,
  `PRO.PRC.LAYER.TERMS`) are unchanged.
