---
type: Finding
title: A ledger's reinsurance bad debt splits by cover exactly, but a stitched peel can book it only when it is linear in each recovery
description: Decision (f) of reinsurer-default.md splits a panel's expected credit loss over the covers so that the legs sum to the total at every atom and a layer's share does not depend on the peel order; the joint source of an occurrence ledger carries it when a reinsurer's line is exactly the same across the occurrence tier, and a stitched peel, whose rows are each their own marginal, has it only with no collateral and no correlation, and only where its rows need not be moved onto the grid.
tags: [reinsurance, credit-risk, reinsurer-default, pnl, ledger, occurrence]
status: stable
generated: { by: claude-code/local-session, at: 2026-11-30T00:00:00Z }
verified: { by: process:ci, at: 2026-11-30T00:00:00Z }
sources:
  - id: test
    resource: ../validation/tests/aggregate_reinsurer_default_pnl_layers.rs
    title: validation/tests/aggregate_reinsurer_default_pnl_layers.rs
  - id: design
    resource: ../docs/design/pnl.md
    title: docs/design/pnl.md (decision 9)
  - id: default
    resource: ../docs/design/reinsurer-default.md
    title: docs/design/reinsurer-default.md (decisions (d) and (f))
---

# Finding

* Reinsurer `r`'s expected credit loss at an atom, `c = (1 - R) (E - C)^+
  pbar`, split by decision (f) as `c s_l X_l / E`, gives each layer a share
  that sums to `c` across the layers and does not depend on the order in
  which a walk or a peel reaches them, because the collateral is netted
  across the whole tower. A running net part way up a peel is therefore
  not the bad debt of the same panel on the partial tower: with
  collateral, fewer layers would leave more of it to cover them.
* At a certain default (`p = 1`) the expectation is the draw, so the
  ledger's per-cover legs equal `Panel::apply`'s `credit_loss` by layer
  year by year to `1e-12`, both on an annual source and on the
  occurrence ledger over simulated event-set years (the occurrence tier
  applied to each event, the aggregate cover to the net). With the
  factor, the occurrence ledger's mean is within four standard errors of
  20,000 simulated years.
* The joint source of `occurrence_ledger` carries only the occurrence
  tier's total cession `T`. A reinsurer's exposure on the tier is exactly
  `s T` when its line is the same on every occurrence layer with a share,
  and is not recoverable from `T` otherwise. The comparison must be
  exact: a certain defaulter with no line on one layer and `1e-10` on
  another that cedes `1e12` loses 100 under `Panel::apply`, which any
  tolerance on the lines would have booked as 0.
* On the stitched `occurrence_peel` each row is its own marginal. The bad
  debt is a nonlinear function of several rows (the collateral through
  `(E - C)^+`, the correlation through the gross rank), so neither its
  marginal nor its mean is available in general. With no collateral and
  a probability of default that does not move with the gross loss, layer
  `l`'s leg is `beta_l X_l`, `beta_l = sum of (1 - R) p s_l`, an affine map
  of its recovery row. The running nets are not: compounding the
  per-claim map `x - sum of (1 - beta_l) c_l(x)` on the grid splits each
  off-grid value between two grid points (one claim of 1, fully ceded at
  `beta = 0.5`, nets to 0.5 every year but came out with an sd of 0.5),
  and each separately compounded row loses a different tail on a short
  grid, so the means stop footing (Poisson(2) on 4 points: 9.0625
  against 9.2114). Exact rows need every occurrence layer to cede a fixed
  share of each claim, each row then the gross aggregate's atoms scaled;
  an excess occurrence layer beside the bad debt makes a running net the
  sum of two marginals whose joint no row carries. On the aggregate
  layers each row is a function of the occurrence net and is exact at its
  atoms. Behind an aggregate tower the occurrence layers must carry no
  bad debt, or the aggregate running nets would depend on two marginals
  at once.
* A coarse occurrence grid moves mass in three distinct ways:
  `fft_bivariate` accumulates the mass beyond the grid onto its last row
  and column (`Binomial(2, 0.5)` claims of 1 on a `2 × 2` grid give
  `[0.25, 0.75]`, not the `[1/3, 2/3]` of conditioning on a loss of at
  most 1), its circular buffer aliases mass beyond the buffer onto low
  cells, and `occurrence_source` drops cells below `1e-15` of the total.
  The ledger ranks the atoms it receives in order and normalizes the rank
  intervals over their total mass, so the probabilities of default
  average to `p` over the source as given, the boundary atom standing for
  its tail at the boundary's value.
