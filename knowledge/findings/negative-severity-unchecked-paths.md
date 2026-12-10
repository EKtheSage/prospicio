---
type: Finding
title: A severity with a negative origin where no test looks, judged by reading the code
description: "Beside the tested list of negative-severity-entry-points: the functions of prospicio-aggregate and prospicio-pricing judged right for a severity that can be negative by reading them (layers at an attachment that is not negative, the distribution function, the quantile, the draws), the functions that take a Grid and so are guarded by the grid builders, the reason for each refusal, and what is not covered: prospicio-reserving takes a severity in excess.rs and bayes/excess_prior.rs with no check, and layer_share of a lognormal shifted by -100 returns a share of 1.07. None of this is asserted by a test."
tags: [prospicio-prob, prospicio-aggregate, prospicio-pricing, prospicio-reserving, severity, affine, generalized-pareto, negative-shift, guards]
status: draft
generated: { by: claude-code/local-session, at: 2026-12-09T23:30:00Z }
sources:
  - id: tested
    resource: negative-severity-entry-points.md
    title: the tested list of refusals and of what is right as it is
  - id: reserving
    resource: ../crates/prospicio-reserving/src/excess.rs
    title: layer_share, layer_at_shift and the scale-shift excess patterns
  - id: design
    resource: ../docs/design/distributions.md
    title: Decisions for Severity, the rule for a severity that can be negative (#1340)
---

# Facts

No test asserts the statements below. They come from reading the code at
the change that allowed a negative shift (#1340), and from two scratch
runs that are named as such.

* **Judged right as they are:** `Layer::occurrence_moments` (layers at the
  layer's own attachment, which is not negative); the casualty exposure
  rating (differences of limited values at limits that are not negative,
  and the survival function); `occurrence_pml`; the simulations
  (`simulate_events`, `Hawkes::event_set`), which take any `Distribution`
  and pass a draw on as drawn; and the characteristic-function engine,
  whose `ChfLaw::affine` always took a shift of either sign.
* **Guarded through the grid builders:** Panjer's recursion, the FFT, the
  ruin functions, the bivariate and pick functions and the layer
  statistics take a `Grid`, which starts at zero by construction.
* **Why each is refused:** policy limits take their limited values from
  zero (the limited value at a negative limit is the limit itself); an
  `Affine` takes the inner survival as 1 below its shift in its layers; a
  grid starts at zero, and before the check the builders put the mass
  below zero on the first point; the exposure curve, the increased limit
  factor and the loss elimination ratio are ratios of limited values from
  zero; the insurance charge is 1 and the savings 0 at an entry ratio of
  zero for a loss from zero up alone; the program views of the occurrence
  PML bisect a program's function of an occurrence from zero. A truncation
  is refused by rule and not for a wrong number that was found: in a
  review's scratch run with the check removed (not repeated since),
  `Truncated::new` of the lognormal shifted by -100 on the window from 0
  to 500 agreed with a quadrature in its mean, variance, third moment and
  one limited value; a window that starts above zero, the quantiles, the
  draws, the fourth moment and a generalised Pareto inside were not run.
* **Before the change:** the generalised Pareto from a negative location
  had `lev(l) = ∫_0^l S` beside `stop_loss(r) = mean − r` for `r <= 0`, so
  the two did not sum to the mean (read in the code of the commit before,
  not run there), and the constructors of `Truncated`, `PolicyLimits` and
  `Affine` took one, so a saved document could hold it under a wrapper.
* **Not covered:** `prospicio-reserving` takes a severity in `excess.rs`
  (`layer_share`, `layer_at_shift` and the scale-shift excess patterns,
  which are ratios and differences of limited values) and in
  `bayes/excess_prior.rs` (`ExcessPrior::from_severity`), and has no
  check. In a scratch run, `layer_share` of the lognormal(5, 0.5) shifted
  by -100 on the unlimited layer from zero returned 1.0720: the positive
  part, 73.08, over the signed mean, 68.17. For a generalised Pareto from
  a negative location those functions now read a `lev` of the loss as it
  is, where they read that of the positive part.

# Why

The guard for `prospicio-reserving` belongs to the Reserving lane, which
the change that allowed the shift did not open; until it is added, a
severity that can be negative gives a share above 1 there without an
error.
