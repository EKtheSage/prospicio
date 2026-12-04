---
type: Finding
title: The Bayesian logistic credibility fit reproduces Morris (2026) on Commercial Auto within print rounding plus four seed sds except b_Z, and parameter uncertainty does not close the scalar fit's Small-band coverage gap
description: NUTS from the MAP mode with the paper's sampler (4 chains, 1000 + 1000 draws, target acceptance 0.97, seed 48) on the hash-checked Commercial Auto extract meets every printed tercile-model number of Sections 3.4 and 5.3 under the rule |x - paper| <= half-unit + 4 sd over seeds 1 to 10, except b_Z (0.0505 against 0.058; seeds 0.0498 to 0.0549). Held-out wMSE 7.970e-3 (paper 7.96e-3), MWFB R*(0.95) 1.588 (159%), LOO differences 7.51 (3.46) and 37.16 (16.06). Posterior predictive 95% coverage is 130/192 for the tercile fit (paper about 67%), and 122/192 (Small 27) for the scalar fit against Table 11's 67.2% (Small 35).
tags: [models, credibility, logistic-credibility, bayesian, nuts, coverage, commercial-auto]
status: draft
generated: { by: claude-code/t3-worktree, at: 2026-12-03T23:00:00Z }
sources:
  - id: paper
    resource: https://arxiv.org/abs/2606.08692
    title: "Morris (2026), Logistic Credibility with Temporal Decay, Sections 3.4 and 5.3, Listing 2, Tables 3, 10 and 11, Appendices C and D"
  - id: repo
    resource: https://github.com/jakem87/logistic-credibility
    title: jakem87/logistic-credibility (MIT), the brms model and the plug-in predictions at the posterior means
  - id: test
    resource: ../validation/tests/models_bayes_logistic_credibility.rs
    title: Mode and grid-integration checks (run in CI, bayes leg c) and the ignored Commercial Auto test
---

# What was found

* **The tolerance rule.** Each printed paper number `x` with print
  half-unit `h` is met when `|x̂ - x| ≤ h + 4s`, where `x̂` is the fit at the
  paper's seed 48 and `s` the sd of `x̂` over seeds 1 to 10 of the same
  sampler. The rule was fixed before the seed-48 fit was compared with the
  paper; the `s` are embedded in the test.[^test]
* **Results at seed 48** (about 2.6 s, no divergence, R̂ at most 1.004,
  bulk ESS at least 646, tail ESS at least 1128):

  | Quantity | prospicio | Paper | `s` |
  |---|---|---|---|
  | `α` and 95% interval | -0.2209 [-0.3243, -0.1189] | -0.222 [-0.321, -0.121] | 0.0014 |
  | `β` and 95% interval | 0.1265 [0.0721, 0.1825] | 0.127 [0.072, 0.180] | 0.0008 |
  | `a_Z` | 0.5642 | 0.561 | 0.0021 |
  | `b_Z` | 0.0505 | 0.058 | 0.0016 (**not met**) |
  | `λ` Small, Mid, Large (plogis of the mean logit) | 0.592, 0.839, 0.131 | 0.60, 0.84, 0.13 | 0.0031, 0.0027, 0.0008 |
  | `λ` intervals | [0.267, 0.890], [0.472, 0.978], [0.033, 0.279] | [0.27, 0.90], [0.44, 0.98], [0.03, 0.28] | |
  | Held-out wMSE (`10⁻³`) | 7.970 | 7.96 | 0.0040 |
  | MWFB posterior mean, plug-in, `R*(0.95)` | 1.409, 1.443, 1.588 | 141%, 144%, 159% | 0.0011, 0.0010, 0.0044 |
  | HN posterior mean, plug-in, `R*(0.95)` | 0.733, 0.734, 0.760 | 73%, 73%, 76% | 0.0002, 0.0002, 0.0007 |
  | ELPD tercile minus scalar (SE) | 7.51 (3.46) | 7.3 (3.4) | 0.26 (0.014) |
  | ELPD scalar minus no decay (SE) | 37.16 (16.06) | 36.9 (16.0) | 0.28 (0.091) |
  | Tercile 95% coverage, 192 rows | 130 (67.7%; 34, 43, 53) | about 67% | 0.97 rows |

  The posterior means of `λ` are 0.580, 0.802, 0.145: the paper's values
  are the plug-in of the logit's mean, as its companion code computes them.
  MWFB's `Z` is 0.629 [0.497, 0.754] and its load `R* - mean` 17.9 points
  (paper "about 19"); HN's load is 2.7 points. No PSIS `k̂` is above the
  threshold in the three fits.[^test][^paper]
* **`b_Z` is the one miss.** 0.0505 against 0.058: seeds 1 to 10 lie in
  [0.0498, 0.0549] (sd 0.0016), so the gap 0.0075 exceeds the tolerance
  0.0071. The test asserts our own seed band for it. Two known differences
  from the brms fit could move it and neither has been shown to: the flat
  prior on the log shape where brms puts `Gamma(0.01, 0.01)` on the shape
  (a shift of about `1e-3` in the log shape), and the chains' start at the
  mode rather than brms's random inits. The ML slope of #1234 was -0.08
  with SE 0.19, so the data barely identify it.[^test]
* **Coverage and the Small band.** The scalar-decay fit's posterior
  predictive covers 122 of 192 (63.5%; Small 27, Mid 43, Large 52), its MAP
  plug-in 121 (27, 42, 52), against Table 11's 67.2% (35, 41, 53). Adding
  parameter uncertainty does not close the Small band's 8 hits; the plug-in's
  missing uncertainty is not their cause. Reported, not asserted.[^test]
* **Exactness checks.** The fit's mode equals an independent unbounded MAP
  refit to `1e-9`, the density equals the GLM log-likelihood plus prior at
  every draw, and a one-parameter posterior matches grid integration of a
  gamma density written out in the test (mean within 4 MCSE, sd within
  `4 sd / √(2 ESS)`, three quantiles within `4 √(p(1-p)/ESS_p)`) at 16
  parameter-seed pairs in the full run.[^test]

[^paper]: Morris (2026), Listing 2, Sections 3.4 and 5.3, Tables 3, 10 and 11.
[^test]: `validation/tests/models_bayes_logistic_credibility.rs`, run 2026-12-03 in release on Windows on the extract with sha256 `6ea2023f...` (the Commercial Auto test with `--ignored`, seeds 1 to 10 by a temporary loop not kept in the file).
