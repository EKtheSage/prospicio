---
type: Finding
title: Equal ratios leave round-off in Mack's sigma and the Munich rho
description: Link ratios all equal at an age give Mack's sigma a round-off value near 1e-15 instead of 0, since y - f x keeps the rounding of f x (the rounded 45/33 times 11 is 14.999999999999998), and paid-to-incurred ratios all equal give the Munich rho the same, since the ratio of the sums can lie a unit in the last place away; prospicio takes equal f64 ratios as a deviation of exactly 0 and keeps the formula for any ratios that differ.
tags: [reserving, mack, munich, bootstrap, numerics, round-off]
status: stable
generated: { by: claude-code/local-session, at: 2026-12-03T12:00:00-08:00 }
verified: { by: process:ci, at: 2026-12-03T12:00:00-08:00 }
sources:
  - id: triangle
    resource: ../docs/design/triangle.md
    title: Design note, triangle, development factors
  - id: design
    resource: ../docs/design/reserving-v02.md
    title: Design note, reserving v0.2, decisions 33 and 39
  - id: test
    resource: ../validation/tests/reserving_equal_ratios.rs
    title: Validation test of equal ratios
---

**Mack's sigma.** At an age whose link ratios `y/x` are all the same
`f64`, every ratio lies on the factor and the deviation is 0, but Mack's
`sum x^(alpha - 2) (y - f x)^2` keeps the round-off of `f x`. Paid rows
11, 15, 30, 33 have first link ratios 15/11 each; the volume-weighted
factor is the rounded 45/33, which equals the rounded 15/11, yet 11 times
it is 14.999999999999998, so the sigma was 6.6e-16. Its Pearson residuals
were 0, which looked like a variation of 0 drawn from a positive sigma: the
Munich bootstrap's residual process found no pool for a column that
needed none and failed every simulation, and with the columns swapped the
normal process's standard deviation reached 5e40[^test]. Proportional
first links on different exposures do the same (969.07, 30 and 763.9 times
1.88 each give ratios of 1.88 each, and nonzero `y - f x`)[^triangle]; their
factor, 1.8799999999999997, sits a unit in the last place below the
ratios, so with the sigma at 0 the Pearson residual is a ratio over 0,
infinite rather than 0/0, and the bootstrap takes any residual that is not
finite as NaN[^design].

**The Munich rho.** The rho of an age is `sum P (I/P - q^-1)^2` with
`q^-1` the ratio of the sums, which can lie a unit in the last place from
ratios that are all equal: incurred 1.88 times paid on exposures 1500.3,
47.7 and 1100.1 gives every `I/P` 1.88 and the sums' ratio
1.8800000000000001. The round-off rho made the ratio residuals finite and
the slope nonzero, and the fit failed with a non-finite projection, where
incurred exactly twice paid gives the chain ladders[^design].

**The rule.** A deviation is exactly 0 when every ratio it uses is the same
`f64`, with no tolerance: ratios a unit in the last place apart (15 and
15.000000000000002 over 11) keep the formula's sigma near 1e-16, a resampled
sigma, a residual pool and varying reserves; `P/I` a unit in the last place
apart keep a positive rho[^test]. Mack's rule needs the factor to be made
of the compared ratios alone: an origin moving from 0 to a positive value
adds its next value to the volume-weighted factor without a ratio (0 to 30,
10 to 20 and 20 to 40 give the factor 3 from ratios of 2), so the equal
ratios are off the factor and keep the formula's sigma, `sqrt(30)`, with
the youngest standard error 59.14; an origin staying at 0, or the
regression weights, add nothing, and the sigma is 0[^test].

**Cancelling residuals and the bootstrap's re-estimates.** The opposite
failure: ratios that differ (1.3 and 1.3000000000000003 over 1 and 26)
whose `f x` rounds to `y` give plain residuals of 0 and a sigma of 0. A
residual that comes out 0 is taken fused (`mul_add`), which gives the
exact 6.096514164465497e-16 and leaves every other residual as it was. In
the Munich bootstrap the re-estimated `sigma*` and `rho*` of equal pseudo
ratios had the same round-off as the fit (near 1e-17 for `sigma*`,
8.7e-15 for `rho*`), and the log-linear fill took it as a point: a last
paid `sigma*` of 12788938.75 instead of 0.000205891. Equal pseudo ratios,
and for `rho*` equal ratios over every cell, which the centre averages,
are now a measured 0 before the fill[^design][^test].

[^triangle]: `docs/design/triangle.md`, development factors.
[^design]: `reserving-v02.md` decision 33 item 2 and decision 39 item 5.
[^test]: `validation/tests/reserving_equal_ratios.rs`.
