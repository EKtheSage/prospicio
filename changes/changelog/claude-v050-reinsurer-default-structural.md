### Aggregate and reinsurance

- `StructuralPanel` and `StructuralReinsurer`, a structural model of
  reinsurer default: a reinsurer with market share `m` and capital `K`
  fails in a simulated year when `m L > K` on the industry's loss `L`,
  given by year (or by path-year over a term), with a fixed recovery or a
  pro-rata estate's `R K / (m L)`. `apply`, `by_reinsurer`, `apply_term`
  and `by_reinsurer_term` give the same components as `Panel`'s, take no
  seed, and stay in default for the rest of a term with the breach year's
  recovery. Python, R and JavaScript bindings tracked in #1242 (#1238).
