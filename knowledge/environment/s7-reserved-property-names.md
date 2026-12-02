---
type: Environment Fact
title: S7 refuses some property names
description: S7 0.2.2's new_class() refused a property named names, class or dim, so the APC fit's canonical coefficient names are the names of its coefficients vector; S7 1.0.0, which the R package requires since #1261, accepts those names.
tags: [environment, r, bindings, s7]
status: deprecated
generated: { by: claude-code/local-session, at: 2026-11-24T23:00:00Z }
stale_after: 2027-05-24T00:00:00Z
sources:
  - id: check
    resource: process:local session claude/apc-glm-bindings, 2026-11-24
    title: S7::new_class("t", properties = list(<name> = S7::class_any)) for names, class, dim, levels and x under S7 0.2.2 and R 4.5.3
  - id: s7-1
    resource: process:local session t3/s7-lifecycle-error-calls (#1261), 2026-12-02
    title: The same check under S7 1.0.0 and R 4.5.3
---

# Deprecated (2026-12-02)

* S7 1.0.0 accepts properties named `names`, `class` and `dim`, and the R
  package requires S7 1.0.0 since #1261, so the limit below no longer
  binds a new class. `apc_glm_fit` keeps its names on `coefficients`; see
  [S7 1.0's package hooks](/environment/s7-package-api.md).[^s7-1]

# Facts (2026-11-24)

* S7 0.2.2 (R 4.5.3) stops `new_class()` with "property can't be named:
  names" for a property called `names`, and the same for `class` and `dim`.
  `levels` and ordinary names are accepted.[^check]
* An R binding's S7 class therefore cannot mirror a Rust field or Python
  attribute called `names`. `apc_glm_fit` (#979, PR 7) gives the canonical
  coefficient names as the names of its `coefficients` vector, as
  `odp_glm_fit` does, where Python's `ApcGlmFit` has `names`.[^check]

[^check]: The check above, run while binding the APC GLM in R.
[^s7-1]: The same check under S7 1.0.0.
