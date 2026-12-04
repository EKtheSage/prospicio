---
type: Finding
title: The Bayesian logistic credibility fit with Listing 2's shape prior reproduces Morris (2026) on Commercial Auto within print rounding plus four seed sds, and parameter uncertainty does not close the scalar fit's Small-band coverage gap
description: NUTS from the MAP mode with the paper's sampler (4 chains, 1000 + 1000 draws, target acceptance 0.97, seed 48) and Listing 2's priors, including brms's Gamma(0.01, 0.01) on the gamma shape, on the hash-checked Commercial Auto extract meets every printed tercile-model number of Sections 3.4 and 5.3 under the predeclared rule |x - paper| <= half-unit + 4 sd over seeds 1 to 10, b_Z included (0.0520 against 0.058, tolerance 0.0069; with a flat shape prior it was 0.0505 and missed). Held-out wMSE 7.967e-3 (paper 7.96e-3), MWFB R*(0.95) 1.586 (159%), LOO differences 7.62 (3.48) and 36.93 (16.03). Posterior predictive 95% coverage is 128/192 for the tercile fit (paper about 67%), and 123/192 (Small 28) for the scalar fit against Table 11's 67.2% (Small 35).
tags: [models, credibility, logistic-credibility, bayesian, nuts, coverage, commercial-auto]
status: draft
generated: { by: claude-code/t3-worktree, at: 2026-12-04T12:00:00Z }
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
  paper's seed 48 (the designated run) and `s` the sd of `x̂` over seeds 1 to
  10 of the same sampler. The rule and each `s` were fixed by the first
  calibration, before the seed-48 fit was compared with the paper, and are
  kept as declared in the test.[^test]
* **Results at seed 48**, with Listing 2's `Gamma(0.01, 0.01)` prior on the
  shape `exp(log_shape)` (about 2.6 s, no divergence, R̂ at most 1.0022,
  bulk ESS at least 1011, tail ESS at least 1229):

  | Quantity | prospicio | Paper | `s` (declared) |
  |---|---|---|---|
  | `α` and 95% interval | -0.2222 [-0.3285, -0.1191] | -0.222 [-0.321, -0.121] | 0.0014 |
  | `β` and 95% interval | 0.1270 [0.0720, 0.1830] | 0.127 [0.072, 0.180] | 0.0008 |
  | `a_Z` | 0.5642 | 0.561 | 0.0021 |
  | `b_Z` | 0.0520 | 0.058 | 0.0016 (met: gap 0.0060, tolerance 0.0069) |
  | `λ` Small, Mid, Large (plogis of the mean logit) | 0.590, 0.842, 0.128 | 0.60, 0.84, 0.13 | 0.0031, 0.0027, 0.0008 |
  | `λ` intervals | [0.263, 0.888], [0.466, 0.977], [0.032, 0.278] | [0.27, 0.9], [0.44, 0.98], [0.03, 0.28] | |
  | Held-out wMSE (`10⁻³`) | 7.967 | 7.96 | 0.0040 |
  | MWFB posterior mean, plug-in, `R*(0.95)` | 1.408, 1.442, 1.586 | 141%, 144%, 159% | 0.0011, 0.0010, 0.0044 |
  | HN posterior mean, plug-in, `R*(0.95)` | 0.733, 0.734, 0.760 | 73%, 73%, 76% | 0.0002, 0.0002, 0.0007 |
  | ELPD tercile minus scalar (SE) | 7.62 (3.48) | 7.3 (3.4) | 0.26 (0.014) |
  | ELPD scalar minus no decay (SE) | 36.93 (16.03) | 36.9 (16.0) | 0.28 (0.091) |
  | Tercile 95% coverage, 192 rows | 128 (66.7%; 33, 42, 53) | about 67% | 0.97 rows |

  The companion code reports `λ` as `plogis` of the logit's posterior mean
  (the column above); the posterior means of `λ` itself are 0.578, 0.804,
  0.143. The two worked rates: MWFB's `Z` is 0.629 [0.503, 0.756], its rate
  interval [1.186, 1.620] and its load `R* - mean` 17.8 points (paper
  "about 19"); HN's `Z` is 0.656 [0.534, 0.778] and its load 2.7 points.
  No PSIS `k̂` is above 0.7 in the three fits at seed 48.[^test][^paper]
* **Ten-run calibration of the corrected model.** The designated run (48)
  passes every comparison using the declared SDs or those recomputed from
  runs 1 to 10. For example, the recomputed SDs were `α` 0.0018, `β` 0.0011, `a_Z` 0.0031, `b_Z` 0.0021, wMSE 0.0030,
  MWFB `R*` 0.0050, and LOO 0.21 and 0.22. Tercile coverage ranged from 128 to 132 rows.
  Individual runs can miss. Run 2 gave a Mid-band lower endpoint of 0.51102
  against the printed 0.44, outside the declared tolerance of 0.0662.
  `b_Z` lies in [0.0511, 0.0568], every run below the paper's 0.058, so a
  gap remains whose cause is not known.[^test]
* **`b_Z` and the shape prior.** With a flat prior on the log shape (the
  first implementation) the designated `b_Z` was 0.0505 (seeds 1 to 10 in
  [0.0498, 0.0549]), a gap of 0.0075 against the tolerance of 0.0069, so it
  missed. The prior moves the MAP log shape by -0.0015 and MAP `b_Z` by
  0.0001. Reweighting the original draws for the new prior changed their
  mean `b_Z` from 0.050515 to 0.050728. A fresh NUTS run gave 0.051973. The ML slope of #1234 was
  -0.08 with SE 0.19, so the data barely identify it.[^test]
* **Pareto `k̂` near 0.7.** One held-in observation (row 74) has `k̂` near
  0.7: above it in the no-decay fit at seeds 1 and 8 (0.706, 0.721) and in
  the tercile fit at seed 1 (0.720), so the LOO comparisons carry that
  caveat at other seeds.[^test]
* **Coverage and the Small band.** The scalar-decay fit's posterior
  predictive covers 123 of 192 (64.1%; Small 28, Mid 43, Large 52), its MAP
  plug-in 121 (27, 42, 52), against Table 11's 67.2% (35, 41, 53). Adding
  parameter uncertainty does not close the Small band's gap; the plug-in's
  missing uncertainty is not its cause. Reported, not asserted.[^test]
* **Exactness checks.** The fit's mode equals an independent unbounded MAP
  refit to `1e-9`, the density equals the GLM log-likelihood plus prior at
  every draw, and a one-parameter posterior matches grid integration of a
  density written out in the test (mean within 4 MCSE, sd within
  `4 sd / √(2 ESS)`, three quantiles within `4 √(p(1-p)/ESS_p)`), including
  `log_shape` under the `Gamma(0.01, 0.01)` prior with its Jacobian, at 24
  parameter-seed pairs in the full run.[^test]

On the twelve-account synthetic prior-coverage panel, rotating the rows by
one account changed which start had the highest reported objective on
Windows. The five values differed by about 2e-11 at a log posterior of
140.16. Four starts met the gradient test. Selecting the converged start
within that rounding difference preserves a valid MAP for sampling.

[^paper]: Morris (2026), Listing 2, Sections 3.4 and 5.3, Tables 3, 10 and 11.
[^test]: `validation/tests/models_bayes_logistic_credibility.rs`, run 2026-12-04 in release on Windows on the extract with sha256 `6ea2023f...` (the Commercial Auto test with `--ignored`, seeds 1 to 10 by a temporary loop not kept in the file).
