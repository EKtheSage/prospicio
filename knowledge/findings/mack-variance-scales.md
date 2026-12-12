---
type: Finding
title: Interpolating Mack variances across different averages
description: An age's regression exponent fixes the monetary scale of its process variance and the sigmas used to fill a missing value.
tags: [reserving, chain-ladder, mack]
status: stable
generated: { by: codex/local-session, at: 2026-12-12T11:45:00Z }
verified: { by: process:ci, at: 2026-12-12T11:45:00Z }
sources:
  - id: ages
    resource: ../validation/tests/reserving_age_estimators.rs
    title: Mixed Mack risk and uniform estimators on GenIns and RAA
  - id: pseudo
    resource: ../crates/prospicio-reserving/src/bootstrap/age_estimators.rs
    title: Direct averages on the ODP pseudo triangle
---

# Mack variance scales by age

For starting cumulative loss C and regression exponent a, the next
cumulative amount has conditional variance `sigma^2 * C^(2-a)`. A change
of currency unit by a factor of b therefore multiplies sigma by
`b^(a/2)`. In particular simple, volume and regression averages give
dimensionless, square-root amount and amount scales, respectively.

The last observed development link on GenIns has one pair. Its simple
sigma can be filled from the other ages' simple estimates on their kept
pairs, even when those ages use volume or regression for their own fits.
On RAA changing the first age's exclusions can affect the last sigma
through the fitted line. The mixed Mack recursion reproduces each first
projected cell's conditional error after saving and loading the fit.

An older reader would accept the missing common exponent as a NaN
and lose the scale for the projected cells. Version 2 marks every
document enclosing a mixed Mack fit, including a segmented bootstrap.
A common exponent needs no new fields. On RAA, replacing a five-period
global window by all-period volume estimates at every link produces
the same saved fit and analytical calendar-year errors as the default
Mack fit. A named origin exclusion still prevents the closed form.
