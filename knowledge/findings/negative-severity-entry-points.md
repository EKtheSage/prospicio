---
type: Finding
title: Which entry points assume a loss from zero up, and what a severity with a negative origin gets from each
description: "A severity can start below zero in three ways: an Affine with a negative shift, a generalised Pareto from a negative location and, since #1338, a kappa distribution whose finite lower end is negative (a mixture may hold any). Its mean, variance, raw moments, distribution function, quantiles, lev and stop_loss are of the loss as it is; their layer methods read a negative attachment as zero, so the layer from zero is of the positive part. The functions that read a loss from zero up refuse such a severity through Distribution::require_non_negative, whose error names the argument and gives the lower end of the support, lower_bound(): the three wrappers, the three grid builders, tail_moments at a negative threshold, the grid sizing and audit functions, an attritional class, the program views of the occurrence PML, the exposure curve of a severity, the increased limit factor, the loss elimination ratio and the insurance charge. No loss lies below lower_bound(): policy limits start at their lowest limit when it is below the base severity's lower end. compound_moments (signed raw moments), the collective model's layer methods and a layer's coefficient of variation (layers from zero or above) are right as they are. Each statement is asserted by a test; what was only read in the code is in negative-severity-unchecked-paths."
tags: [prospicio-prob, prospicio-aggregate, prospicio-pricing, severity, affine, generalized-pareto, policy-limits, negative-shift, layers, guards]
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

Each statement below is asserted by a test of
`validation/tests/probability_negative_shift.rs`, with a lognormal(5, 0.5)
shifted by -100 (negative with a probability of about 21%) unless another
severity is named. What was judged by reading the code alone is in
[negative-severity-unchecked-paths](negative-severity-unchecked-paths.md).

* **Refused, in `prospicio-prob`:** `Truncated::new`, `PolicyLimits::new`,
  `Affine::new` over an inner severity that can be negative,
  `Grid::local_moment`, `Grid::rounding`, `Grid::lower`, and
  `severity_fit::tail_moments` at a negative threshold. Each error is
  `InvalidParameter` with the argument's name and the lower end of the
  support as its value.
* **Refused, in `prospicio-aggregate`:** `recommend_grid`, `fft_auto`,
  `recommend_portfolio_grid`, `audit_grid`, `validate_grid`,
  `audit_portfolio_grid`, `AttritionalClass::new` (its loss ratio),
  `program_occurrence_exceedance` (the ceded view) and the ceded and net
  views of `program_occurrence_pml`.
* **Refused, in `prospicio-pricing`:** `SeverityCurve::new`,
  `TabulatedCurve::from_severity`, `ilf`, `loss_elimination_ratio` and
  `InsuranceCharge::from_severity`.
* **Right as they are:** `compound_moments` under a Poisson count (its
  mean, variance and third cumulant, `E[N] E[X³]` with the signed third
  moment integrated in the test); `layer_mean`, `layer_variance`,
  `layer_std_dev` and `excess_frequency` of `CollectiveModel` at a layer
  that attaches above zero (100 xs 25, a negative binomial count with mean
  2 and variance 3); `layer_cv` at the same layer; `occurrence_exceedance`;
  and the gross view of `program_occurrence_pml`, which is the quantile.
* **Changed to be right:** `CollectiveModel::mean` and `variance` are
  `E[N] E[X]` and `E[N] Var[X] + Var[N] E[X]²` of the losses as they are
  (the count with mean 2 and variance 3 tells the two terms apart), and
  the unlimited layer from zero, the positive part, is larger than that
  mean. The `lev` and `stop_loss` of a generalised Pareto from a negative
  location are of the loss as it is: for a unit exponential from -1,
  `lev(l) = -exp(-(l + 1))` and `stop_loss(l) = exp(-(l + 1))` for
  `l >= -1`, which sum to the mean, 0.
* **NaN:** `Dist::skewness` and `Dist::excess_kurtosis` of a mixture that
  holds a component which can be negative. An `Affine` has its inner
  severity's, and a generalised Pareto from a negative location those of
  the same law from zero.
* **No loss lies below `lower_bound()`:** the distribution function is
  exactly zero a part in `1e9` under it for a lognormal, a Pareto, a
  gamma, the generalised Pareto from either side of zero, `Affine`, policy
  limits, truncations and mixtures, nested in one another. Policy limits
  start at their lowest limit with a weight when it lies below the base
  severity's lower end: a
  Pareto from 100 under limits of 50 and 1000 in equal weights has
  `lower_bound() = 50` (and `quantile(0) = 100`, the base's, as before),
  and shifted by -80 it starts at -30 and is refused by `Grid::rounding`,
  `recommend_grid`, `ilf`, `Truncated::new` and `Affine::new`. That
  shifted loss has `quantile(0) = 20`, and a mixture that holds it
  `quantile(0) = 0`, so the two readers of `quantile(0)` as a sign ask
  `lower_bound()` too: the third moment of the layer from zero is of the
  positive part (the raw third moment plus `0.5 * 30³`, against a closed
  form), and the mixture's skewness and excess kurtosis are NaN.
* A negative shift that leaves the support at or above zero (a Pareto from
  100 less 100, or less 40) passes the check, which reads `lower_bound()`
  and not the shift, and a truncation and policy limits are built over it.
* **Saved documents:** a document of `truncated`, `policy_limits` or
  `affine` over a `generalized_pareto` with a negative location is refused
  by `Dist::from_json` with the same error; the generalised Pareto from a
  negative location alone, and an `Affine` with a negative shift, read
  back.
* **Fit to targets:** `fit_targets_wrapped` under a fixed negative shift
  refuses a mean or a quantile target that is negative ("must be
  positive"), though the wrapped loss has such a mean or quantile.
* **A kappa distribution (#1338):** `prospicio_prob::Kappa` with a finite
  lower end below zero (location -2, scale 3, `k = -0.2`, `h = 0.5`, from
  -3.94) is refused by `Truncated::new`, `PolicyLimits::new`,
  `Affine::new` and `Grid::rounding` with the same error, each under the
  name of its own argument, and one from 732
  is taken by all four; its `lev` and `stop_loss` are of the loss as it is
  and sum to the mean from the 1% quantile to the 99.9% quantile, and its
  layers read a negative attachment as zero
  (the unit tests of `crates/prospicio-prob/src/kappa.rs`, and
  `validation/tests/probability_kappa.rs` for a mixture that holds one).
  A kappa distribution without a lower end (`h <= 0` with `k >= 0`), or
  with a shape above 1, is not a severity: `Dist::as_severity` gives
  `None` for it.

# Why

`docs/design/distributions.md`, "Decisions for `Severity`": the shift is
allowed and refused only where a method needs a loss that is not negative,
and a layer of an `Affine` keeps the reading it had (an attachment below
zero is zero, as for the generalised Pareto). The families do not all read
a negative attachment that way: the note lists those that take the first
layer moment from the attachment given.
