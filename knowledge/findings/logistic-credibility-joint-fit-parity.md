---
type: Finding
title: The joint gamma fit of logistic credibility reproduces the companion code's maximum-likelihood optima and Morris (2026) Tables 13 and 10 on Commercial Auto, but the gamma on positive outcomes does not recover S1's coefficients
description: On the 96-company Commercial Auto runtime extract, prospicio's bounded projected Newton fit reaches the companion code's L-BFGS-B optimum on all five cases (log-likelihood within 3e-6), reproduces Table 13 at omega 1, 0.57 and 0 and the likelihood-ratio statistic 47.7 (paper 48), and Table 10's two accounts at the paper's posterior means; the tercile Mid decay runs to its upper bound 6, and the ML slope b_Z = -0.08 has sandwich SE 0.19. On the paper's S1 simulation the gamma fit on the positive outcomes converges but gives a = -6.21 and b = 1.33 (seed 1) against -ln K = -4.35 and 1, and meets the original thresholds on only 2 of 8 seeds; recovery from the full counts is the Poisson fit of #1235.
tags: [models, credibility, logistic-credibility, buhlmann-straub, parity, optimisation]
status: draft
generated: { by: claude-code/t3-worktree, at: 2026-12-02T22:00:00Z }
sources:
  - id: paper
    resource: https://arxiv.org/abs/2606.08692
    title: "Morris (2026), Logistic Credibility with Temporal Decay, Sections 2, 4 and 5.3, Tables 10 and 13"
  - id: repo
    resource: https://github.com/jakem87/logistic-credibility
    title: jakem87/logistic-credibility (MIT), python/credibility.py (build_panel, _nll_gamma, _multi_optim)
  - id: script
    resource: ../validation/scripts/logistic_credibility_fit_comauto.py
    title: Independent port of the companion code's maximum-likelihood fits, writing validation/reference/logistic_credibility_fit_comauto.csv
  - id: test
    resource: ../validation/tests/models_logistic_credibility_fit.rs
    title: Nesting, the likelihood-ratio refusals and S1 (run in CI) and the ignored Commercial Auto parity, Table 13 and Table 10 tests
  - id: rows
    resource: ../validation/tests/models_logistic_credibility_comauto_rows.rs
    title: Row-level prediction parity of the scalar and continuous fits with the port's gitignored fit_rows.csv (ignored in CI)
---

# What was found

* **Companion-code parity.** The independent port of the companion code
  (L-BFGS-B, numerical gradients, five starts from `default_rng(48)`) gives
  held-out wMSE `8.71811e-3` (scalar `λ`, issue: about `8.72e-3`) and
  `8.35473e-3` (continuous `λ`, about `8.36e-3`). prospicio's fit reaches the
  same optimum: weighted log-likelihood `181.222422` against `181.222422`
  (scalar), `187.148169` against `187.148166` (continuous; prospicio's is
  higher), `190.098527`, `42.714033` and `-151.814385` against the same values
  (tercile `λ` at `ω` = 1, 0.57, 0), parameters within `5e-3`. At the companion
  code's parameters the two log-likelihoods agree to `1e-9`
  relative.[^script][^test]
* **Row-level predictions.** For the scalar and continuous cases the port's
  relative rate on each of the 672 evaluated rows (480 training, 192 held
  out; 1998 to 2000 are history only), keyed by company code, accident year
  and split, matches this crate's components at the port's parameters to
  `1.6e-15`, and this crate's own fit through `predict` to `6.1e-6` (scalar)
  and `2.9e-4` (continuous, its decay slope on the bound -5 in both fits),
  within a `5e-3` tolerance fixed before the run. A one-year key shift and a
  case swap miss by 0.52 or more. The rows stay in the gitignored
  `fit_rows.csv`.[^rows]
* **Table 13.** At `ω = 1`: `b_Z = -0.0818`, mean `Z` by tercile `0.672`,
  `0.654`, `0.633`, held-out wMSE `8.0908e-3`, calibration slopes `1.474` and
  `1.058` on the absolute scale; at `ω = 0.57`: `b_Z = -0.289`, `Z` `0.747`,
  `0.690`, `0.614`, wMSE `8.439e-3`; at `ω = 0`: `b_Z = -0.975`, `Z` `0.877`,
  `0.739`, `0.490`, wMSE `12.593e-3`. All round to the paper's printed values;
  the slopes match on the absolute scale, not the relative one. The
  likelihood-ratio statistic of the free slope against the B-S slope is
  `47.74` (paper 48).[^paper][^script]
* **The Mid decay runs to its bound.** In the tercile fit the `Mid` band's
  logit decay reaches the companion code's upper bound 6 (`λ = 0.9975`), as
  the paper's text says; the continuous fit's slope sits at its lower bound
  -5. Both get `NaN` sandwich errors, and the likelihood-ratio test's
  chi-square reference is approximate there.[^paper][^test]
* **`b_Z` is weakly identified.** The `ω = 1` sandwich errors are
  complement intercept `0.063`, complement slope `0.047`, `a_Z` `0.267`,
  `b_Z` `0.191`, `log_shape` `0.187`, Small decay `0.455`, Large decay
  `0.741`. The MAP slopes are `0.018` (Listing 2 priors, held-out wMSE
  `8.069e-3`, nothing at a bound) and `-0.044` (Listing 4, `8.190e-3`); the
  paper's Bayesian `0.06` is prior-driven. The geometric blend's scalar fit
  (the paper's `μ^(1-Z) R^Z`, the log of the decayed arithmetic rate) holds
  out `8.8369e-3`.[^test]
* **Table 10.** At the paper's posterior means with all seven lags and the
  training constants, the two worked-example accounts' credibility weight,
  complement, decayed experience, rate and actual ratio each round to the
  percent the paper prints (`Z` 63% and 66%, rates 144% and 73%); the
  unrounded per-account values stay in the gitignored
  `target/logistic_credibility/fit_rows.csv`.[^paper][^test]
* **S1 as Appendix F states it, under the gamma.** 1,000 accounts,
  exposure log-mean 1.5, entry in years 3 to 7, year 8 held out, zero
  counts kept as history, `StreamRng(1, 0)`: 2,996 rows before year 8, of
  which 1,703 have a positive count (the estimation rows, 546 without
  history) and 1,293 none. The fit converges in the interior at
  `a = -6.21005`, `b = 1.32869`, against `-ln K = -4.35061` and 1; its
  log-likelihood 914.626103 equals the gamma density written out in the
  test to `1e-9`. Over seeds 1 to 8 all
  fits converge in the interior but only seeds 3 and 7 meet `|b - 1| < 0.2`
  and `|a + ln K| < 1`; `b` runs from 0.79 to 2.03. The positive-count rates
  are a selected sample, inflated most at small exposure, so the gamma on
  them does not estimate the unconditional Poisson coefficients; that
  recovery is #1235's Poisson fit. For v0.6.0, the gamma fit is validated
  against the positive-count population intercept of −5.52616 and slope of
  1.22980. The original 2-of-8 result remains a published diagnostic
  ([S1 gamma population](logistic-credibility-s1-gamma-population.md)).[^paper][^test]
* **High-exposure sanity check.** With exposure log-mean 4.5 instead, entry
  in years 1 to 5 and no holdout, zero counts are rare and the raw slope
  lies in [0.888, 1.098] and `a + ln K` in [-0.669, 0.550] over seeds 1 to 8;
  seed 1 gives `a = -4.310` and `b = 0.979`, and the likelihood-ratio test
  of the B-S slope p = 0.81.[^test]
* **The likelihood-ratio test refuses what it cannot establish.** On an
  eight-account panel, a no-decay fit at `ω = 0` against the scalar-decay
  fit at `ω = 1` differs by 56.0 in twice the log-likelihood, an artefact of
  the weights that the test used to pass as a chi-square statistic before it
  compared case weights, and a fit stopped at zero iterations still got a
  p-value;
  both are now refused, as are posterior modes, different samples of the
  same size and no decay against a decay bounded by `logit λ ≤ 6`. Table
  13's slope test passes every check.[^test]
* **Nesting is a property of the families, not of the fitted point.** A
  check that only placed the restricted fit's estimate inside the full
  model's bounds and fixed values passed comparisons whose families cross.
  On the high-exposure panel (seed 1, 1,000 accounts, fixed complement, no
  decay, `ω = 0`), a restricted fit with `Z` fixed at 1/2 and the gamma
  shape free (log shape 2.17187) against a full fit with that shape fixed
  and `Z` free gave a statistic of 371.0 on `df = 1`; a restricted
  intercept free over [-2, 2] against a full interval of width 0.4
  containing its optimum also passed. The test now computes the range of
  every full coefficient over the whole restricted family (fixed values as
  points, free ones over their bounds, an intercept onto each band of a
  complete band set) and refuses both, while a column fixed at 0, an
  unused band partition and equal exposures (statistic 4.172748, not
  weighted, at exposure 0.1 or 1 throughout) are accepted.[^test]
* **Fixed constraints are imposed before inputs and aliasing are judged.**
  A band column of another partition fixed at 0 leaves the log-likelihood
  unchanged and is not read (the B-S slope test keeps 0.3344481 on 1 df),
  and an intercept with the Small band fixed at 0 and Mid and Large free is
  the same model as the intercept with Mid and Large: both give 0.0029284
  on 2 df against the scalar decay. Counting declared columns refused both.
  A band fixed elsewhere is still read, and a free intercept with every
  band free is still refused as aliased.[^test]
* **Levels nest, not coefficient names.** Intercept and band coefficients
  reach the likelihood only as each band's level `I + B_g`, so a check by
  name judged one parametrisation of a model and refused others of the
  same family. A scalar decay in [-4, 4] nests in an intercept with Small
  fixed at 0.5 (log-likelihood 58.2519054, 0.0193912 on 2 df, the same as
  the design that omits Small with shifted bounds) and in a fixed
  intercept with three free bands (58.2484972, 0.0125749 on 2 df, as the
  pure band design in [-5, 5]). The test now bounds every level and every
  difference of levels, the restricted intercept cancelling in the
  differences, and still refuses a scalar decay in [-6, 6] against the
  Small-shifted design, whose Small level cannot go below -5.5.[^test]
* **Identification depends on the rows each part acts on.** `Z` moves no
  mean on a row without history and the decay none on a row with one
  usable lag or equal lag values. On the eight-account panel with A, D and
  G training only in their first year (so no Small row has a history), a
  free `z.band:Small` left the likelihood ratio against `z.intercept = 0`
  at 21.4034033 but counted 2 df (p = 2.25e-5) where the identified test
  has 1 (p = 3.72e-6); it is now refused. Band levels equal throughout the
  full family because no column reads the bands are a structural equality,
  not a boundary: one and three bands both give 4.2809463 on 1 df with
  `boundary` false.[^test]
* **Inertness must hold over the whole family.** `Z` cannot move a row's
  mean where the complement and the historical rate are the same constant
  throughout the family (a fixed complement equal to a single lag's rate):
  there a free `z.band:Small` kept the identified LR 1.4790650 but counted
  2 df (p 0.477 instead of 0.224); it is refused, in both blends, while a
  complement 25% off the history, or an estimated complement, keeps the
  column. With one usable lag a fixed decay at logit 0 is the model without
  decay: 0.5237002 on 1 df, no boundary, whichever fit carries it.[^test]
* **Constancy is a property of the row, not of the part.** A free
  coefficient whose design entry is 0 on a row cannot move it. With the
  complement intercept fixed at 0, a free `complement.band:Mid` and every
  Small training row's one lag set to 1, the Small complement is
  `exp(0) = 1` throughout the family, equal to the rate, so a free
  `z.band:Small` moves no mean; judged by whole part it counted 2 df for an
  unchanged statistic (35.4521 on the panel's ratios, 36.2638 on a decaying
  signal: p 1.72e-9 reported as 1.33e-8). The test now reads each row's
  design entries as the fit evaluates them and refuses the column; a free
  `complement.band:Small` (Small complement 1.416) keeps it, as does a free
  decay intercept against a decay whose intercept is fixed and only its Mid
  column free. A standardised continuous feature is exactly 0 only at the
  training mean bit for bit: on the eight-account panel the Small accounts
  training in 2003 alone sit at the mean period, so with the complement
  intercept fixed at 0 a free `period` column leaves their complement at 1
  and a free `z.band:Small` beside it is refused, while a free
  `log_exposure` column, not 0 there, keeps it (2 df).[^test]
* **A free column that is 0 on every acting row is a null direction,
  whatever its kind.** On sixty accounts in three bands where `Z` acts only
  on the Mid rows and every Mid account trains in 2003 (the training mean
  period, so the standardised period is exactly 0 there), a free `z.period`
  changed no prediction or log-likelihood between -1 and 1 but turned the
  valid 51.7360228 on 1 df (p 6.35e-13) into 2 df (p 5.83e-12). The test
  now refuses any free column, intercept, band or continuous feature, whose
  design entry as the fit evaluates it is exactly 0 on every row its part
  acts on, in either fit; a free `decay.period` where the decay acts only
  on such rows is refused the same way, a fixed offset on the inert Small
  band keeps the valid test, and Mid accounts training on either side of
  2003 restore 2 df (52.2607974). Fixing the period coefficient at 1 in
  either fit leaves the original 1-df comparison unchanged when all Mid
  accounts train in 2003. With Mid periods on either side of 2003, that
  same offset changes predictions and requires a counterpart.[^test]

[^paper]: Morris (2026), Tables 10 and 13 and Section 5.3.
[^repo]: `jakem87/logistic-credibility` inspected 2026-12-02.
[^script]: `validation/scripts/logistic_credibility_fit_comauto.py`, run 2026-12-02 on the extract with sha256 `6ea2023f...`.
[^test]: `validation/tests/models_logistic_credibility_fit.rs`, run 2026-12-02 with `--ignored` on Windows.
[^rows]: `validation/tests/models_logistic_credibility_comauto_rows.rs` (ignored in CI; runtime extract and `fit_rows.csv`), run 2026-12-04 on Windows in release.
