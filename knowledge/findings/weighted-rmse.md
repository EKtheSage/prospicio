---
type: Finding
title: Large amounts in weighted root mean squared error
description: A finite root mean squared error can have an unrepresentable squared error or total weight.
tags: [models, metrics, precision]
status: stable
generated: { by: codex/local-session, at: 2026-12-12T07:31:00Z }
verified: { by: process:ci, at: 2026-12-12T09:18:00Z }
sources:
  - id: cases
    resource: ../validation/tests/models_weighted_rmse.rs
    title: Model scoring tests for signed and large amounts
---

Two errors of magnitude 10^200 and weights of magnitude 10^308 have
weighted root mean squared error 10^200. Both squaring the errors and
adding the unscaled magnitudes overflow a binary64 number.[^cases]

Dividing weights by their largest magnitude before summing gives a
finite denominator. Taking the Euclidean norm of the errors scaled by
the square roots of the normalized weights avoids forming their squares.
Scale the two amounts individually when their difference overflows.

[^cases]: Positive-weight Gaussian deviance and large-amount cases.
