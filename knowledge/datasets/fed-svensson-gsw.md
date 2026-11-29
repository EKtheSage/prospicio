---
type: Dataset
title: The Federal Reserve's Svensson Treasury curve (Gurkaynak, Sack and Wright)
description: feds200628.csv, the daily Nelson-Siegel-Svensson parameters and zero yields of the US Treasury curve since 1961; 38 days from 1990 to 2026-11-20 transcribed for the ESG's Svensson parity.
resource: ../validation/reference/svensson_gsw_feds200628.csv
tags: [esg, yield-curve, svensson, treasury, federal-reserve]
status: stable
generated: { by: claude-code/cloud-session, at: 2026-11-29T15:40:00Z }
verified: { by: process:ci, at: 2026-11-29T15:40:00Z }
sources:
  - id: fed
    resource: https://www.federalreserve.gov/data/yield-curve-tables/feds200628.csv
    title: Federal Reserve Board, The U.S. Treasury Yield Curve, 1961 to the Present (downloaded 2026-11-29)
  - id: gsw
    resource: https://doi.org/10.1016/j.jmoneco.2007.06.029
    title: Gurkaynak, Sack and Wright (2007), The U.S. Treasury yield curve, 1961 to the present, Journal of Monetary Economics 54
  - id: tests
    resource: ../validation/tests/aggregate_esg_svensson_gsw.rs
    title: the_published_parameters_give_the_published_yields, a_fit_to_the_published_yields_recovers_the_curve_to_a_basis_point
---

# Facts

* The file is 16.7 MB and 17,084 lines on 2026-11-29 (last day
  2026-11-20): a disclaimer, a legend, then one row per business day with
  `BETA0` to `BETA3`, `TAU1`, `TAU2` and the zero, par, forward and
  one-year forward rates at 1 to 30 years.[^fed]
* `BETA0` to `BETA3` and the `SVENYxx` zero yields are in percent,
  continuously compounded; `TAU1` and `TAU2` in years. Holidays carry `NA`
  in every column, early years have no long yields, and a Nelson-Siegel day
  (before the Svensson term was added) has `BETA3 = 0` and `TAU2 = -999.99`.[^fed]
* The yields are published to 4 decimals of a percent on some days and to
  12 on others; the published parameters reproduce them to within
  5e-5 percent (half a unit of the 4th decimal) on all 38 days kept.[^tests]
* The parameters are often ill-conditioned: on 10 of the 38 days `TAU1`
  and `TAU2` nearly coincide and `BETA2` and `BETA3` are large and opposite
  (2012-01-03: -586.8 and 587.2, taus 4.667 and 4.702), so only the curve,
  not the parameters, is identified; `Svensson::fit` recovers the curve to
  a basis point at 1 to 30 years and between them on every day.[^tests]
* `www.federalreserve.gov` is refused from cloud sessions; the file was
  read through a browser on the user's computer, and the rows kept were
  checked against `validation/scripts/svensson_gsw.py`'s selection by
  their SHA-256.
