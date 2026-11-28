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
