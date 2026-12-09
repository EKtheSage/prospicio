---
type: Finding
title: A Cholesky factor does not survive L Lᵀ and a new factorisation bit for bit, so a copula document saves the factor
description: For 600 random correlation matrices of 4, 5 and 6 dimensions, 288 gave a factor that differs in some bit after the correlation matrix L Lᵀ was multiplied out and factorised again, so a copula saved by its correlation matrix would not reload to the same draws; the document writes the factor and rebuilds with from_factor, and a correlation matrix is accepted only as the alternative key of a hand-written document.
tags: [copula, serialisation, cholesky, numerics, bit-for-bit]
status: stable
generated: { by: claude-code/local-session, at: 2026-12-08T12:00:00Z }
verified: { by: process:ci, at: 2026-12-08T12:00:00Z }
sources:
  - id: test
    resource: ../crates/prospicio-prob/src/copula_serial.rs
    title: Unit test a_factor_that_does_not_survive_its_correlation_reloads_exactly, run in every cargo test
  - id: note
    resource: ../docs/design/risk.md
    title: Design note, the copulas and their saved document
---

# What was found

`GaussianCopula` and `StudentTCopula` store only the lower-triangular
Cholesky factor `L` of their correlation matrix.[^test] The matrix is
`L Lᵀ`, computed on request by `correlation()`. Multiplying it out rounds
each entry, and a new factorisation of the rounded matrix need not return
the `L` it came from.

A test draws random correlation matrices (a normalised product `A Aᵀ`, a
fixed seed) of 4, 5 and 6 dimensions, builds each copula with `new`,
rebuilds it from `correlation()` with `new`, and compares the factors bit
for bit. Of 600 matrices tried, 288 differ in at least one entry of the
factor. A copula saved by its correlation matrix would therefore reload
with a different factor, and draw different numbers from the same random
number generator state.

# What the document does

The `risk_rs.copula` document writes the factor and reads it back through
`from_factor`, which checks it and keeps it as given, so the reload writes
the same text and draws the same numbers bit for bit. A document with a
`correlation` key and no `factor` key is read through `new`, with its
validation; it is the form for a document written by hand or by another
program, and it need not reload to the factor of a copula that wrote it.[^note]

[^test]: `crates/prospicio-prob/src/copula_serial.rs`, the test `a_factor_that_does_not_survive_its_correlation_reloads_exactly`.
[^note]: `docs/design/risk.md`, "What exists", the copulas' saved document.
