### Excel

- Completed triangles on the sheet (#1251, #1272): `PRO.RES.CL.COMPLETED`,
  `PRO.RES.MACK.COMPLETED`, `PRO.RES.EL.COMPLETED`, `PRO.RES.BF.COMPLETED`,
  `PRO.RES.BENKTANDER.COMPLETED`, `PRO.RES.CAPECOD.COMPLETED`,
  `PRO.RES.ODP.COMPLETED`, `PRO.RES.MACK.BOOT.COMPLETED`,
  `PRO.RES.BAYES.ODP.COMPLETED` and `PRO.RES.BAYES.BF.COMPLETED`. Each
  takes its model function's arguments in the same order and returns the
  fit's grid of observed and projected cells, one statistic at a time:
  the value (the mean for the simulated models), the increments, each
  cell's status, Mack's standard error per cell, and for the bootstraps
  and the Bayesian fits each projected cell's SD and its percentiles at
  the `levels` asked for (5%, 50% and 95% if omitted), one grid per level.
- The Excel add-in's percentile headings tell apart levels that agree to
  four decimals: `PRO.RES.ODP`, `PRO.RES.MACK.BOOT`, the CDR exhibits, the
  Bayesian functions and the completed triangles head 0.5 and 0.5000001 as
  `P50` and `P50.00001`, where both were `P50` (#1272). Other headings are
  unchanged.
