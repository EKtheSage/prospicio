---
type: Finding
title: Identifying a reserving engine across bindings
description: Compiled Rust version pairs are available at fit time and agree with the package release.
tags: [reserving, provenance]
status: stable
generated: { by: codex/local-session, at: 2026-12-12T08:21:00Z }
verified: { by: process:ci, at: 2026-12-12T09:18:00Z }
sources:
  - id: fits
    resource: ../validation/tests/shared_versions.rs
    title: Deterministic and stochastic reserving results
  - id: r
    resource: ../R/prospicio/tests/test-reserving-versions.R
    title: Installed R package and its compiled library
  - id: python
    resource: ../python/tests/test_reserving_versions.py
    title: Installed Python package and its compiled library
---

The probability and reserving crate names and versions recorded in ODP
bootstrap provenance also appear in the version list available to chain
ladder and Mack fits.[^fits] Record that list while fitting. Querying a
different installed library later gives the versions of that build.

The package and engine share the workspace release number in both
bindings. The R and Python tests compare their installed package version
with the versions reported by the native code.[^r][^python]

[^fits]: Cross-check of deterministic models against the ODP bootstrap.
[^r]: Comparison against utils::packageVersion.
[^python]: Comparison against prospicio.__version__.
