---
type: Finding
title: A reinsurer that fails when its share of the industry's loss exceeds its capital gives wrong-way default from the shared catastrophe alone
description: StructuralPanel defaults reinsurer r in year i exactly when m_r L_i > K_r, with no random draw; with the industry's loss L = G / c + L_rest built from the cedant's own loss G, the default frequency in the cedant's worst tenth of years is 2.7 times the overall one and the mean credit loss 3.1 times what the same probability would give independently, and 200,000 years agree with the conditional closed forms within 1.75 standard errors
tags: [reinsurance, credit-risk, reinsurer-default, structural-model, merton, wrong-way-risk, quadrature, determinism]
status: stable
generated: { by: claude-code/local-session, at: 2026-11-30T12:00:00Z }
verified: { by: process:ci, at: 2026-11-30T12:00:00Z }
sources:
  - id: structural
    resource: ../crates/prospicio-aggregate/src/structural.rs
    title: prospicio_aggregate::StructuralPanel and StructuralReinsurer
  - id: test
    resource: ../validation/tests/aggregate_reinsurer_default_structural.rs
    title: validation/tests/aggregate_reinsurer_default_structural.rs
  - id: design
    resource: ../docs/design/reinsurer-default-structural.md
    title: docs/design/reinsurer-default-structural.md
---

# Finding

* A structural reinsurer with market share `m`, capital `K`, recovery `R`
  and collateral `C` defaults in year `i` exactly when `m L_i > K` on the
  given industry loss `L_i` (strictly, so no share or no loss never
  defaults). Default is a function of the year and needs no seed, so the
  result keeps the tower's provenance and has the same bits on 1, 2, 3
  and 8 threads.[^structural][^test]
* Given the cedant's loss `G` and an industry loss `L = G / c + L_rest`
  with `L_rest` lognormal and independent of `G`, the probability of
  default is the lognormal tail `P(L_rest > K / m - G / c)` (1 when the
  threshold is at or below 0), so the mean credit loss of a fixed-recovery
  reinsurer, `E[(1 - R)(s X(G) - C)^+ p(G)]`, and its standard error are
  exact on a fixed grid of `G`. With a pro-rata estate the lost share is
  `1 - R K / (m L)` above the threshold, continuous there when `R = 1`, so
  a trapezoid rule over `L_rest`'s normal score gives its first two moments
  to far below the simulation error.[^test]
* On 1,000 lognormal quantiles of `G` (median 10, sigma 1), 200 years at
  each, `c = 0.05`, `L_rest` lognormal with median 800 and sigma 0.8, a
  `40 xs 20` layer and two reinsurers (10% share, capital 250, fixed
  recovery 0.4, collateral 5, a 60% line; 5% share, capital 120, a pro-rata
  estate with no haircut, a 40% line), the simulated mean credit losses
  are 0.3217 and 0.1520 against exact 0.3262 and 0.1537, z-scores -1.75
  and -1.31.[^test]
* The same years show the wrong-way risk with no correlation parameter:
  the first reinsurer defaults in 12.0% of all years and in 33% of the
  cedant's worst tenth (2.7 times, matching the closed form), and its mean
  credit loss is 0.326 against 0.105 for the same probability of default
  independent of the cedant's loss (3.1 times). How strong the clustering
  is depends on how much of the industry's variance the cedant's own loss
  carries: with `L_rest`'s sigma 0.8 the rest of the market dominates, and
  the ratio is between 2.3 and 2.8 for capitals from 150 to 300.[^test]
* The breach test `m L > K` cannot be made on the rounded product: with
  `m = 0.75`, `L = 1 + 3 eps` and `K = 0.75 + 2 eps`, `m L` rounds down
  onto `K` and hides a default, with `L = 1 + eps` and `K = 0.75 + eps` it
  rounds up onto `K`, and on a subnormal loss it underflows (0.5 times the
  smallest subnormal is 0, so a reinsurer with no capital looked solvent,
  and 0.75 times twice the smallest subnormal rounds to twice it, so a
  pro-rata estate paid 1/2 instead of 2/3). Splitting the three into
  significands and exponents and holding the significands' product exactly
  with an FMA decides it exactly; it agrees with exact integer arithmetic
  on 50,000 random capitals within 3 ulps of the rounded product.[^structural]
* Lines on a layer that sum to `1 + 5e-10`, inside the 1e-9 tolerance,
  lose 500 more than was ceded on a loss of 1e12 unless they are scaled
  to sum to 1 first; capping only the layers' credit losses left the
  reinsurers' credit losses and the net after default 500 above them.[^structural]

[^structural]: crates/prospicio-aggregate/src/structural.rs, unit tests `default_starts_strictly_above_the_capital`, `the_estate_recovers_its_solvency_ratio`, `a_term_of_one_year_gives_applys_values`, `the_breach_test_is_exact`, `the_estate_recovers_its_ratio_on_subnormal_losses` and `lines_within_the_tolerance_share_out_no_more_than_was_ceded`.
[^test]: validation/tests/aggregate_reinsurer_default_structural.rs, run 2026-11-30.
