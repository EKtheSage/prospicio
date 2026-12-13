---
type: Finding
title: Exact occurrence ids and per-risk recoveries
description: Decimal input and cumulative subtraction can change which losses a cover pays.
tags: [aggregate, reinsurance, precision]
status: stable
generated: { by: codex/local-session, at: 2026-12-12T07:00:00Z }
verified: { by: process:ci, at: 2026-12-12T08:19:00Z }
sources:
  - id: ids
    resource: ../python/tests/test_aggregate_occurrence_input.py
    title: CSV and Parquet id tests
  - id: factors
    resource: ../R/prospicio/tests/test-aggregate-occurrence-input.R
    title: R factor and decimal id tests
  - id: recoveries
    resource: ../validation/tests/aggregate_per_risk_rounding.rs
    title: Fully covered risks
---

The text `9007199254740990.5` becomes a whole number in binary64.
Truncating decimal 7.1 and 7.5 also makes them the same id. Either mistake
can turn two separate events into one recovery.[^ids] Factor codes in R
are local to a column. The labels identify events across files.[^factors]

If a fully covered loss of 3 follows 10^16, the difference between rounded
cumulative recoveries is 4. The event's own recovery is 3.[^recoveries]

On the 0.7 maintenance branch, only event set version 3 and year loss
table version 2 interpret `occurrence_ids`. Earlier formats ignore that
field as 0.7.0 did. The document test in
`validation/tests/aggregate_occurrence_ids.rs` checks both behaviours.

[^ids]: Python occurrence input tests.
[^factors]: R occurrence input tests.
[^recoveries]: Rust per-risk rounding tests.
