---
type: Reference Implementation
title: Averages over the latest periods and excluding high and low in chainladder-python and R ChainLadder
description: chainladder-python 0.10.1's Development(n_periods, drop_high, drop_low, preserve) and R ChainLadder 0.2.21's MackChainLadder(weights = W) are the parity references for prospicio_reserving's Development n_periods, drop_high and drop_low; n_periods counts calendar diagonals, the drops rank within them with ties by the starting value and are skipped where they would leave no link ratio, and the exclusions enter the factor, sigma and volume alike. Neither library has a geometric average.
resource: https://github.com/casact/chainladder-python
tags: [reserving, development, chain-ladder, mack, parity, python, r, averages]
status: stable
generated: { by: claude-code/local-session, at: 2026-10-18T12:00:00-07:00 }
sources:
  - id: design
    resource: ../docs/design/reserving-v02.md
    title: Design note, reserving v0.2, decision 13, averages over the latest periods, excluding high and low, and geometric
  - id: python
    resource: ../validation/scripts/reserving_averages_python.py
    title: chainladder-python reference generator for the averages
  - id: r
    resource: ../validation/scripts/reserving_averages_r.R
    title: R ChainLadder reference generator for Mack under exclusion weights
  - id: test
    resource: ../validation/tests/reserving_averages.rs
    title: Validation test of the averages against chainladder-python, R and the books
  - id: links
    resource: ../validation/tests/reserving_link_exclusions.rs
    title: Validation test of the link ratios left out by name, decision 40
---

# Use

`Development(n_periods, drop_high, drop_low)` in chainladder-python is the
reference for the factors, sigmas and chain-ladder ultimates of
`prospicio_reserving::Development` with `n_periods`, `drop_high` and
`drop_low`, on RAA and GenIns with the volume, simple and regression
averages, and for Bornhuetter-Ferguson and Cape Cod totals on the CAS
workers' compensation triangle.[^python] R ChainLadder's
`MackChainLadder(Triangle, weights = W)`, with `W` the 0/1 matrix of the
kept link ratios built by the script, is the reference for Mack's standard
errors under the same exclusions.[^r] Both agree with prospicio at a
relative 1e-9.[^test] Read and checked on 2026-10-18.[^design]

# Behaviour

* **`n_periods` is calendar time.** chainladder-python keeps the cells
  whose valuation is on or after the `n * offset + 1`-th latest valuation,
  where `offset` is the number of development periods in an origin period
  (`val_offset`). On a complete annual triangle that is the link ratios
  ending on the latest `n` diagonals, the same as the latest `n` origins at
  each age; on a sparse or mixed-grain triangle the two differ.
  `n_periods` at or past the number of diagonals uses every link ratio.
  chainladder-python takes that shortcut once `n_periods` is at least the
  number of origins less 1, even on a triangle with a development grain
  finer than its origin grain, where older link ratios remain to cut;
  prospicio keeps to the calendar rule there.
* **`w_` counts one cell too many.** Under `n_periods`, the weights `w_`
  include the starting cell on the latest diagonal, which has no link
  ratio. The regression ignores it, so the number of link ratios actually
  used is the count with a weight above 0 and a finite ratio. prospicio's
  `DevelopmentFit::n_links` is that count.
* **The drops.** Link ratios are ranked by value with ties broken by the
  starting cell's value (`lexsort`), within those `n_periods` keeps. With
  the default `preserve = 1`, an age where the drops would leave no link
  ratio keeps them all and the library warns ("Some exclusions have been
  ignored"). This matches the books: Friedland's medial average of two
  values is their simple average, of one value the value itself.
* **Sigma follows the exclusions.** The factor, sigma (with `kept - 1`
  degrees of freedom) and the volume behind the standard error all use the
  kept link ratios only, in both libraries.
* **Standard errors where sigma is filled in.** At an age whose sigma is
  interpolated, chainladder-python divides it by the square root of the
  first origin's earlier value, not by the volume of the kept link ratios.
  prospicio uses the volume, as R does, so its parity test compares
  standard errors only where sigma is estimated.
* **R falls back to Mack's sigma rule.** In some settings R's
  `MackChainLadder` cannot extrapolate sigma log-linearly and switches to
  Mack's rule with a warning; the R script leaves those cases out and
  lists them in its header.
* **`n_periods = 1`.** chainladder-python computes the factors only and
  warns that there are too few degrees of freedom. In prospicio every sigma
  is then unestimable: the chain ladder and the expected-loss methods fit,
  and Mack is an error.
* **No geometric average.** Neither library has one. prospicio's
  `Average::Geometric` is checked against Friedland's printed geometric
  average of the latest 4 years instead.
* **`drop` and `drop_valuation`.** `drop=('1982', 12)` zeroes the weight of
  origin 1982's link that starts at 12 months, the link from 12 to 24.
  `drop_valuation='1988'` zeroes the weight of every link whose *starting*
  cell is valued at the end of 1988 (`_drop_valuation` takes the cells'
  valuations and drops the last column), so it leaves out the development
  from the 1988 diagonal to the 1989 one, not the links that end on 1988.
  On RAA, `drop=('1982', 12)` gives the factor 2.816738 and the total
  reserve 51,014.77, and `drop_valuation='1988'` the factors 2.857994,
  1.544686, 1.297522, ... and 53,631.34. prospicio's
  `LinkExclusion::Link` and `LinkExclusion::Valuation` follow both
  readings.[^links]
* **The drops rank without the named exclusions.** `_drop_adjustment`
  multiplies the weights of `drop` and `drop_valuation` by those of
  `drop_high` and `drop_low`, which rank the link ratios `n_periods` keeps,
  the ones dropped by name included. With `drop=('1982', 12)` (RAA's
  highest link ratio at 12 months) and `drop_high=1`, the factor at 12 is
  2.816738, the same as with the drop alone: the two remove the same link.
  prospicio ranks only the link ratios still kept after the named
  exclusions, so there the second highest goes too.[^links]
* **R needs a link at every age.** R ChainLadder 0.2.21's
  `MackChainLadder(weights = W)` stops with "lm object does not have a
  proper 'qr' component" when the weights leave an age with no link ratio
  (on RAA, every link that starts on the 1989 diagonal, which holds the
  oldest age's only link). prospicio reports an `Error::Factor` there.
  Its `Mack.S.E` also reads the weights of the projected cells: a 0 there
  makes the standard errors `Inf` (seen on RAA with one link or one origin left out), so a weight matrix should keep 1 off the
  observed links; an age left with one link (the 1988 diagonal on RAA) still gives `Inf`. `reserving_averages_r.R` sets them to 0, and 150 of its 165
  standard error rows are `Inf`, which the parity check's relative
  tolerance passes whatever the result; that the zero weights cause them there is inferred, not confirmed.[^links]

[^design]: Design note, reserving v0.2, decision 13, averages over the latest periods, excluding high and low, and geometric
[^python]: chainladder-python reference generator for the averages
[^r]: R ChainLadder reference generator for Mack under exclusion weights
[^test]: Validation test of the averages against chainladder-python, R and the books
[^links]: Validation test of the link ratios left out by name, `validation/tests/reserving_link_exclusions.rs` (decision 40, issue #1387); chainladder-python 0.10.1 run by hand on 2026-12-11
