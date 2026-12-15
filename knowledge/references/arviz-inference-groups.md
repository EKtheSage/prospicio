---
type: Reference Implementation
title: Inference groups in ArviZ
description: ArviZ 0.23.4 and 1.3.0 accept different inputs for a posterior with log likelihoods and sampling diagnostics.
tags: [python, bayes, validation]
status: stable
generated: { by: codex/local-session, at: 2026-12-12T23:27:00Z }
sources:
  - id: test
    resource: ../python/tests/test_models.py
    title: test_draws_from_arviz
  - id: draws
    resource: ../python/prospicio/models.py
    title: draws_from_inference_data
---

ArviZ 0.23.4 accepts each group as a keyword to `from_dict`. Passing
all three groups as a single positional dictionary creates three
object-valued variables in the posterior. This succeeds at construction
and fails later when the importer reads the samples as numbers.

ArviZ 1.3.0 takes the group mapping as its first argument. The optional
Python check looks for the `posterior` parameter to choose the call.
It imports the draws, compares their mean and bulk effective sample size
with ArviZ, and checks the number of pointwise leave-one-out values.[^test][^draws]

[^test]: Python comparison with the installed ArviZ package.
[^draws]: Python importer for both group representations.
