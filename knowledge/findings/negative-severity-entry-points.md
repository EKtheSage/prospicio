---
type: Finding
title: Which entry points assume a loss from zero up, and what a severity with a negative origin gets from each
description: "A severity can start below zero in two ways: an Affine with a negative shift and a generalised Pareto from a negative location (a mixture may hold either). Its mean, variance, raw moments, distribution function, quantiles, lev and stop_loss are of the loss as it is; their layer methods read a negative attachment as zero, so the layer from zero is of the positive part. The functions that read a loss from zero up refuse such a severity through Distribution::require_non_negative, whose error names the argument and gives the lower end of the support: the three wrappers, the three grid builders, tail_moments at a negative threshold, the grid sizing and audit functions, an attritional class, the program views of the occurrence PML, the exposure curve of a severity, the increased limit factor, the loss elimination ratio and the insurance charge. compound_moments (signed raw moments), the collective model's layer methods and a layer's coefficient of variation (layers from zero or above) are right as they are."
tags: [prospicio-prob, prospicio-aggregate, prospicio-pricing, severity, affine, generalized-pareto, negative-shift, layers, guards]
status: stable
generated: { by: claude-code/local-session, at: 2026-12-09T22:00:00Z }
verified: { by: process:ci, at: 2026-12-09T22:00:00Z }
sources:
  - id: validation
    resource: ../validation/tests/probability_negative_shift.rs
    title: one test for each refusal, and the limited values, layers and TVaR of a shifted lognormal against integrals of its density
  - id: affine
    resource: ../crates/prospicio-prob/src/affine.rs
    title: prospicio_prob::Affine
  - id: trait
    resource: ../crates/prospicio-prob/src/distribution.rs
    title: Distribution::lower_bound and Distribution::require_non_negative
  - id: design
    resource: ../docs/design/distributions.md
    title: Decisions for Severity, the rule for a severity that can be negative (#1340)
---

# Facts

Every refusal below is asserted by a test of
`validation/tests/probability_negative_shift.rs`, one test for each
function, with a lognormal(5, 0.5) shifted by -100 (negative with a
probability of about 21%), and so is each entry under "Right as they
are", "Changed to be right" and "NaN".

* **Refused, in `prospicio-prob`:** `Truncated::new` and
  `PolicyLimits::new` (their moments are layer moments from zero),
  `Affine::new` over an inner severity that can be negative (its layers
  take the inner survival as 1 below the shift), `Grid::local_moment`,
  `Grid::rounding` and `Grid::lower` (the grid starts at zero; before the
  check the mass below zero went to the first point), and
  `severity_fit::tail_moments` at a negative threshold.
* **Refused, in `prospicio-aggregate`:** `recommend_grid`, `fft_auto`,
  `recommend_portfolio_grid`, `audit_grid`, `validate_grid`,
  `audit_portfolio_grid`, `AttritionalClass::new` (its loss ratio), and
  `program_occurrence_exceedance` with the ceded and net views of
  `program_occurrence_pml` (they bisect a program's function of an
  occurrence from zero). Panjer's recursion, the FFT, the ruin functions,
  the bivariate and pick functions and the layer statistics take a `Grid`,
  which is from zero by construction, so the grid builders guard them.
* **Refused, in `prospicio-pricing`:** `SeverityCurve::new` and
  `TabulatedCurve::from_severity` through it (the exposure curve is a
  ratio of limited values from zero), `ilf` and `loss_elimination_ratio`
  (ratios of limited values, not differences), and
  `InsuranceCharge::from_severity` (its charge is 1 and its savings 0 at an
  entry ratio of zero, which holds for a loss from zero up alone).
* **Right as they are:** `compound_moments` (the raw moments are signed);
  the layer methods of `CollectiveModel` and `layer_cv` (layers that
  attach at zero or above); `occurrence_exceedance` and the gross view of
  `program_occurrence_pml` (the distribution function and the quantile).
* **Changed to be right:** `CollectiveModel::mean` and `variance` went
  through the unlimited layer from zero, which is of the positive part;
  under a severity that can be negative they are now `E[N] E[X]` and
  `E[N] Var[X] + Var[N] E[X]²`. The generalised Pareto from a negative
  location had `lev(l) = ∫_0^l S` beside `stop_loss(r) = mean − r` for
  `r <= 0`, so the two did not sum to the mean (a unit exponential from
  -1: `lev(1) + stop_loss(1) = e⁻¹`, the mean 0); both are now of the loss
  as it is.
* **NaN:** `Dist::skewness` and `Dist::excess_kurtosis` of a mixture that
  holds a component which can be negative. An `Affine` has its inner
  severity's, and a generalised Pareto from a negative location those of
  the same law from zero.
* A negative shift that leaves the support at or above zero (a Pareto
  from 150 less 100) is refused nowhere: the check reads
  `Distribution::lower_bound()`, `quantile(0)`, and not the shift.

# Judged by reading the code, with no test

Right as they are: `Layer::occurrence_moments` (layers at the layer's own
attachment, which is not negative); the casualty exposure rating
(differences of limited values at limits that are not negative, and the
survival function); `occurrence_pml`; the simulations (`simulate_events`,
`Hawkes::event_set`), which take any `Distribution` and pass a draw on as
drawn; and the characteristic-function engine, whose `ChfLaw::affine`
always took a shift of either sign.

Not covered: `prospicio-reserving` takes severities in `excess.rs` (ratios
and differences of limited values) and `frequency_severity.rs`, and has no
check. A severity with a negative origin there gives the limited values of
the loss as it is, which those formulas do not expect.

# Why

`docs/design/distributions.md`, "Decisions for `Severity`": the shift is
allowed and refused only where a method needs a loss that is not negative,
and a layer of an `Affine` keeps the reading it had (an attachment below
zero is zero, as for the generalised Pareto). The families do not all read
a negative attachment that way: the note lists those that take the first
layer moment from the attachment given.
