---
type: Finding
title: A binomial tail for checking compound probabilities
description: A thinning example has an exact tail probability below ordinary absolute tolerances.
tags: [aggregate, fft, panjer, precision]
status: stable
generated: { by: codex/local-session, at: 2026-12-14T08:18:00Z }
sources:
  - id: check
    resource: ../validation/tests/aggregate_exact_compound.rs
    title: An exact thinned binomial and two floating-point methods
  - id: ntt
    resource: ../crates/prospicio-aggregate/src/exact.rs
    title: Finite-field transforms and exact reconstruction
---

Take 32 independent trials. A claim occurs with probability 1/2 and has
cost one with probability 1/4, otherwise zero. Each trial contributes
one with probability 1/8. All 32 must do so to reach the last grid point,
so its mass is 2^-96, about 1.26e-29. Even a result of zero at that point
passes an absolute tolerance of 1e-14. It has relative error one.[^check]

An integer calculation recovers numerator one over 2^96. The denominator
exceeds either individual prime modulus. The logarithm of the tail
probability is -96 times the natural logarithm of two. Checking that
value separately distinguishes tail accuracy from a small absolute
error in the middle of the distribution.[^ntt]

[^check]: Exact and floating-point compound tests.
[^ntt]: Implementation and root order certificates.
