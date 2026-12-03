---
type: Finding
title: Dispersion by exposure lifts logistic credibility's held-out 95% plug-in coverage on Commercial Auto from 62.5% to 91.1%, near Morris (2026) Table 11, with the constant-shape Small band 12 points below the paper
description: On the 96-company Commercial Auto runtime extract the gamma fit with log shape linear in log exposure gives phi1 = 0.58 (paper 0.57, 0.50 to 0.63) and 91.1% held-out coverage of 95% plug-in intervals, 90.6 to 92.2% by band, against the paper's 90.6%; constant shape gives 62.5% (paper 67.2%), Small 42.2% against 54.7%, the gap a plug-in interval's missing parameter uncertainty. Rust matches an independent SciPy port to 1e-6 in log-likelihood with identical coverage counts.
tags: [models, credibility, logistic-credibility, dispersion, coverage, commercial-auto]
status: draft
generated: { by: claude-code/t3-worktree, at: 2026-12-03T12:00:00Z }
sources:
  - id: paper
    resource: https://arxiv.org/abs/2606.08692
    title: "Morris (2026), Logistic Credibility with Temporal Decay, Section 2.5.2 and Table 11"
  - id: script
    resource: ../validation/scripts/logistic_credibility_dispersion_comauto.py
    title: Independent SciPy port of the constant and exposure dispersion fits, writing validation/reference/logistic_credibility_dispersion_comauto.csv
  - id: test
    resource: ../validation/tests/models_logistic_credibility_families.rs
    title: The ignored Commercial Auto dispersion and profile tests
---

# What was found

* **Parity with the port.** For five cases (scalar decay with constant
  shape at `ω = 1`; scalar and tercile decay by exposure at `ω = 0` and 1)
  the Rust fits match the SciPy port to about `1e-6` in log-likelihood and
  `5e-3` in parameters, and the held-out coverage counts are identical. The
  companion code fits no dispersion model, so this is a port of Section
  2.5.2, not companion parity.[^script][^test]
* **Coverage against Table 11.** Held-out 95% coverage on the 192 rows of
  2006 and 2007 (overall; Small, Mid, Large): constant shape, `ω = 1`:
  62.5% (42.2, 64.1, 81.3), paper 67.2% (54.7, 64.1, 82.8); by exposure,
  `ω = 0`: 91.1% (90.6, 92.2, 90.6), paper 90.6% (89.1, 93.8, 89.1); by
  exposure, `ω = 1`: 87.5%, paper 88.0%; tercile decay by exposure at
  `ω = 0` and 1: 90.6% and 90.1%, paper 90.6% and 89.6%. The paper's
  intervals are Bayesian posterior predictive and these are plug-in, which
  is narrower where parameters are least certain, the small accounts: the
  constant-shape Small band is the one real discrepancy.[^paper][^test]
* **The dispersion slope.** `φ1` is 0.582 (scalar, `ω = 0`; `φ0 = -2.478`
  on raw `ln E`), 0.519 (`ω = 1`), 0.593 and 0.505 (tercile), inside the
  paper's 0.57 (0.50 to 0.63). Fitted on raw `ln E` (about 7 to 10) the
  intercept sat on the default bound -2, so prospicio centres the
  predictor at the training mean of `ln E` and reports the paper's `φ0`
  separately.[^script][^test]
* **Profile interval of the decay.** The scalar decay's logit has 95%
  profile interval [-2.156, -0.421] (λ 0.104 to 0.396, estimate 0.251,
  weighted) under constant shape at `ω = 1`, and [-0.776, 0.491] (λ 0.315
  to 0.620, estimate 0.468) by exposure at `ω = 0`.[^test]

[^paper]: Morris (2026), Section 2.5.2 and Table 11.
[^script]: `validation/scripts/logistic_credibility_dispersion_comauto.py`, run 2026-12-03 on the extract with sha256 `6ea2023f...`.
[^test]: `validation/tests/models_logistic_credibility_families.rs`, run 2026-12-03 with `--ignored` in release on Windows.
