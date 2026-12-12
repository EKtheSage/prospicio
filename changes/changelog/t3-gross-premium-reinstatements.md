### Aggregate and reinsurance

- Price the investor's position after outwards cover in each simulation.
  `Tower::investor_columns` deducts deposits and paid reinstatements,
  keeps the retained loss and credits commissions. `CashflowTerms::run_deal`
  uses each simulation's premium for collateral and monthly flows.
  Use `DealRun.from_outwards` in Python, `deal_run_from_outwards()` in R
  or `PRO.CAP.TOWER.INVESTOR` in Excel (#1384, #1424).
