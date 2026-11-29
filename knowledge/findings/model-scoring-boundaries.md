---
type: Finding
title: Boundary behavior of model scores
description: Deviance scoring reports an error for a non-finite or out-of-domain prediction.
tags: [models, numerical-methods]
generated: { by: codex/local-session, at: 2026-11-28T12:00:00Z }
verified: { by: process:ci, at: 2026-11-28T12:00:00Z }
sources:
  - id: regression
    resource: ../validation/tests/models_invalid_deviance.rs
    title: Regression tests
---

# Boundary behavior of model scores

A Poisson prediction of -1 and a missing Gaussian prediction have undefined deviance. At a zero Poisson mean the deviance is zero for a zero response and infinite for a positive response. Negative quasi-Poisson increments retain their signed quasi-deviance.

Gini, normalized Gini and ROC require every ranking score to be present. Equal scores enter a single group, including signed zero. Two tied scores for opposite outcomes give Gini zero and ROC AUC 0.5. See `validation/tests/models_missing_rank_scores.rs`.

The probability of zero for Poisson mean 1000 rounds to zero in binary64, while the negative log probability is exactly 1000. Binomial and negative binomial tails likewise require evaluation in log space. Counts off the predictive lattice have infinite negative log score. See `validation/tests/models_discrete_log_scores.rs`.
