---
type: Finding
title: The Poisson fit of logistic credibility recovers S1's credibility constant on average over 50 seeds but not seed by seed, and an estimated decay beats no decay on S2 only by a margin within its noise
description: On Morris (2026) Appendix F's S1 process with every training row and its zero counts, the Poisson fit gives seed-mean raw slope 1.034 and seed-mean a + ln K -0.21 over seeds 1 to 50, its sandwich interval of the slope covering 1 in 47 of 50, but only 21 of 50 seeds meet #1234's per-seed thresholds (the slope's standard error is about 0.4). On S2 the scalar decay's held-out Poisson deviance is 0.96 below no decay on average (standard error 1.0; better in 32 of 50 seeds). The Tweedie fit's distance from the gamma fit shrinks tenfold with each tenfold reduction of 2 - p.
tags: [models, credibility, logistic-credibility, poisson, tweedie, simulation]
status: draft
generated: { by: claude-code/t3-worktree, at: 2026-12-03T12:00:00Z }
sources:
  - id: paper
    resource: https://arxiv.org/abs/2606.08692
    title: "Morris (2026), Logistic Credibility with Temporal Decay, Section 2.5 and Appendix F, Table 7"
  - id: test
    resource: ../validation/tests/models_logistic_credibility_families.rs
    title: S1 and S2 over 50 seeds, the Tweedie near p = 2, likelihood-ratio refusals and profile intervals (run in CI)
---

# What was found

* **S1 under the Poisson.** Appendix F's S1 (1,000 accounts, exposure
  log-mean 1.5, entry in years 3 to 7, year 8 held out, `μ0 = 0.2`,
  `K = 77.53`) fitted by the Poisson with the complement fixed at `μ0`, no
  decay and every training row, zero counts included (2,996 rows on seed 1,
  1,293 without a claim). Seed 1 gives the raw `a = -5.95458`, `b = 1.36873`
  against `-ln K = -4.35061` and 1, `|b - 1|` below its sandwich standard
  error. Over seeds 1 to 50 the mean of `a + ln K` is -0.2125 (sd 1.240) and
  the mean `b` 1.0340 (sd 0.380, range 0.347 to 2.047); the sandwich 95%
  interval of `b` covers 1 in 47 of 50 seeds. A stricter criterion that
  #1235's PR added beyond the issue's simulation requirement, at least
  40 of 50 seeds each within `|b - 1| < 0.2` and `|a + ln K| < 1`, is
  not met: 21 of 50. The estimator is centred on the truth but one S1
  panel, with its small exposures, identifies `b` only to about ±0.4. An
  independent review's estimates on panels of increasing size broadly
  approach (-4.351, 1), consistent with recovery; that is not a proof of
  consistency. The expected Poisson score on S1 as coded has its root at a + ln K = +0.016, b - 1 = -0.010, not exactly at (-ln K, 1), a gap far smaller than one panel's noise ([logistic-credibility-s1-population.md](logistic-credibility-s1-population.md)). The gamma fit of #1234 on
  the positive outcomes alone met the thresholds on 2 of 8
  seeds.[^paper][^test]
* **S2, estimated decay against none.** With ψ uniform on [0.1, 0.6] and a
  stationary AR(1) transient (`σ_B = 0.20`, `σ_W = 0.35`), the held-out
  year-8 Poisson deviance of the scalar-decay fit minus that of `λ = 1`
  over seeds 1 to 50 has mean -0.960, sd 7.105, standard error 1.005: the
  decay is better in 32 of 50 seeds (the paper's Table 7: 66% against B-S)
  but not significantly so, and the fitted `λ` correlates 0.17 with ψ.
  Because the default decay box stops at logit 6, `λ = 1` is a limit of
  the decay model; seven seeds end at that bound, 7e-4 to 9.6e-3 below the
  `λ = 1` fit in sample.[^paper][^test]
* **The Tweedie tends to the gamma.** On S1 seed 1's positive rows the
  largest coefficient difference between the Tweedie and the gamma fit is
  0.154 at `p = 1.9`, 0.0155 at 1.99 and 0.00155 at 1.999, log-likelihood
  914.560 against the gamma's 914.626.[^test]
* **Profile intervals at the bound.** On S2 the 95% profile interval of
  the decay's logit is [-6, 6], open at both ends, on seed 1 (estimate at
  the bound), [-6, 0.93] on seed 2, [-0.115, 6] on seed 3 and
  [-1.41, 0.70] on seed 4, so a single panel often leaves `λ` unbounded on
  one side.[^test]

[^paper]: Morris (2026), Appendix F and Table 7.
[^test]: `validation/tests/models_logistic_credibility_families.rs`, run 2026-12-03 in release on Windows.
