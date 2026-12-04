---
type: Finding
title: On S1 as the project codes it, the positive-count gamma fit of logistic credibility targets a* + ln K = -1.18, b* - 1 = +0.23, outside #1234's original thresholds; the selection on N > 0 makes the gap
description: Integrating the expected score of the gamma fit that #1234's S1 test runs (gamma on the rates of the training rows with a positive count, zero-count years kept as history, case weights E / mean(E), one common shape, fixed complement mu0, lambda = 1, arithmetic blend) gives an interior root a* = -5.52616, b* = 1.22980, stable to 2e-11, with no other maximum found over the box the default bounds imply. Under a gamma risk with every row scored the root is (-ln K, 1) to 1e-12; the positive-count selection alone moves it by (-1.25, +0.25). A 40-million-account Monte Carlo agrees within 1.2 standard errors. Per 1,000-account panel the sandwich sd is 1.18 for a and 0.354 for b; a 20,000-account fit lies within 0.8 SE of the root.
tags: [models, credibility, logistic-credibility, gamma, simulation, selection, buhlmann-straub]
status: draft
generated: { by: claude-code/t3-worktree, at: 2026-12-04T20:00:00Z }
sources:
  - id: paper
    resource: https://arxiv.org/html/2606.08692v2#A6
    title: "Morris (2026), Logistic Credibility with Temporal Decay, Appendix F"
  - id: script
    resource: ../validation/scripts/logistic_credibility_s1_gamma_population.py
    title: Quadrature of the gamma fit's expected score with the selection, controls, uniqueness scan, Monte Carlo check (writes validation/reference/logistic_credibility_s1_gamma_population.csv)
  - id: test
    resource: ../validation/tests/models_logistic_credibility_s1_gamma_population.rs
    title: The reference's controls, the fixture tie, a 20,000-account fit against the root (run in CI); eight seeds and a 200,000-account fit (ignored, release)
---

# What was found

* **The question (#1234).** The S1 gamma test of
  `models_logistic_credibility_fit.rs` fits the gamma likelihood to the rates
  `N / E` of the training rows with `N > 0`; #1234's original criterion asked
  for `a` near `-ln K` and `b` near 1 (`|a + ln K| < 1`, `|b - 1| < 0.2`),
  which 2 of 8 seeds met. What does that fit estimate in the population?[^paper][^test]
* **The score.** The gamma log-density's derivative in the mean `r` is
  `alpha (y - r) / r^2`, so the shape and the weight normalisation factor out
  of the `(a, b)` score; with `w = E` the row score is
  `1{N > 0} (N - E r) (C / E~ - mu0) z (1 - z) / r^2 (1, ln E~)`. Its
  expectation is the all-count term plus a selection term
  `r e^B q(B + ln mu0 + u)`, `q(t) = E[e^(0.15 eps) exp(-e^(t + 0.15 eps))]`,
  in which the current exposure and the risk are tied, so the account
  log-mean `B` is integrated jointly with the risk.[^script]
* **The root.** `a* = -5.52616`, `b* = 1.22980`: `a* + ln K = -1.1755`,
  `b* - 1 = +0.2298`, outside both original thresholds, so an infinite panel
  misses them too. Stable to 2e-11 across nodes, steps, design nodes, range
  and the `q` and `v` grids; the Hessian is negative definite; the expected
  objective scanned on a 0.25-step grid over the box the default bounds imply
  peaks in the grid cell next to the root, and ascents from the four
  quadrants' centres reach it (no other maximum found). On the fit's
  standardised scale `a_Z = -2.520`, `b_Z = 1.187`, interior; pseudo-true log
  shape 0.976.[^script]
* **Where the gap comes from.** Gamma risk, every row scored: `(-ln K, 1)` to
  1e-12. Gamma risk, positive rows: `(-1.247, +0.255)` from the target.
  Lognormal risk, every row: `(+0.031, -0.019)`. The selection on `N > 0`,
  not the lognormal law, moves the root.[^script]
* **Independent check.** A 40-million-account simulation scored from the
  density on the simulated `N > 0` rows agrees with the quadrature within 1.2
  standard errors at the root and at `(-ln K, 1)`, where the score is more
  than 300 standard errors from zero.[^script]
* **The fitter.** The simulator reproduces the existing seed-1 fit
  (`a = -6.21005`, `b = 1.32869`); every estimation row's rate equals the
  integrated formula to 1e-12. A 20,000-account fit: `a = -5.65870`,
  `b = 1.28998`, z -0.53 and 0.80 from the root, joint chi-square 55 from
  `(-ln K, 1)`, log shape 0.969. By hand: 200,000 accounts at seeds 2, 3 and 4 at joint
  chi-square 4.96, 4.41 and 5.27 on 2 degrees of freedom (their mean within
  1.1 standard errors of the root; the sum 14.6 on 6 degrees of freedom
  suggests the sandwich understates the spread somewhat); seeds 1 to 8 at
  joint chi-square 0.8 to 10.4 from the root.[^test]
* **Uncertainty.** Sandwich sd per 1,000-account panel 1.18 for `a` and 0.354
  for `b`, correlation -0.97, so intercept and slope are poorly separated, and
  the per-seed threshold 0.2 on `b` is below one panel's noise. The 2e-11 is
  the quadrature's numerical stability; the independent bound on its accuracy
  is the Monte Carlo's resolution, about 0.006 in `a` and 0.002 in `b`.[^script]

[^paper]: [Morris (2026), Appendix F, S1 simulation](https://arxiv.org/html/2606.08692v2#A6).
[^script]: `validation/scripts/logistic_credibility_s1_gamma_population.py`, run 2026-12-04 with numpy 2.5.5 and scipy 1.18.1 (about 40 minutes on Windows).
[^test]: `validation/tests/models_logistic_credibility_s1_gamma_population.rs`, run 2026-12-04 on Windows in release.
