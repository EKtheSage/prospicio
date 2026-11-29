---
type: Finding
title: "The mixture upper endpoint is the largest component endpoint"
description: "The probability-one quantile of a bounded severity mixture returns the largest component endpoint."
tags: [prospicio-prob, mixture-endpoint]
generated: { by: codex/implementation, at: 2026-11-28T19:17:33+00:00 }
verified: { by: process:ci, at: 2026-11-28T19:17:33+00:00 }
sources:
  - id: regression
    resource: https://github.com/EKtheSage/prospicio/issues/1170
    title: Issue 1170 and its numerical example
---

# The mixture upper endpoint is the largest component endpoint

Every component of a severity mixture has positive weight. Probability one is first reached at the largest component upper endpoint. A component with unbounded support makes the mixture endpoint infinite, however small its weight.

The regression test is in `validation/tests/prob_mixture_endpoint.rs`.
