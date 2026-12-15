---
type: Finding
title: One occurrence across classes - collapse, run the layer, split pro rata
description: A per-occurrence layer on losses of several classes that share an occurrence id reads each occurrence's total and splits its cession back pro rata to the parts; a one-stage tower on an unlabelled set cedes what it cedes on the rolled-up set bit for bit, labelled and inuring results agree to rounding, and a year with no shared id runs the old path bit for bit (2026-12-11).
tags: [aggregate, reinsurance, catastrophe, occurrence, labels, year-loss-table]
status: stable
generated: { by: claude-code/local-session, at: 2026-12-11T12:00:00-08:00 }
verified: { by: process:ci, at: 2026-12-11T12:00:00-08:00 }
sources:
  - id: test
    resource: ../validation/tests/aggregate_occurrence_ids.rs
    title: The two-class storm against the rolled-up set, the split by class, inuring, scope, top-and-drop, interlocking and the bit-for-bit cases
  - id: tower
    resource: ../crates/prospicio-aggregate/src/reinsurance/tower.rs
    title: Tower::year_by_event, the occurrence path for layers on the loss basis
  - id: old-ylt
    resource: https://github.com/EKtheSage/prospicio/blob/v0.7.1/R/prospicio/tests/test-aggregate-occurrence-ids.R
    title: The seven names returned for version 1 in R 0.7.1
  - id: old-fields
    resource: https://github.com/EKtheSage/prospicio/blob/v0.7.1/python/tests/test_aggregate_loss_table_documents.py
    title: The Python 0.7.1 dictionary without optional fields
  - id: ylt-fields
    resource: ../python/tests/test_aggregate_loss_table_documents.py
    title: A year loss table without optional columns
  - id: ylt-list
    resource: ../R/prospicio/R/aggregate.R
    title: ylt_from_json returns the occurrence_ids element in R
  - id: note
    resource: ../docs/design/aggregate.md
    title: Design note, "One occurrence across classes (#1383)"
---

# Finding

A cat event that hits two classes of one deal is one occurrence to a cat
excess of loss. With one loss per class, the layer saw each part as its own
occurrence and ceded too little; rolling the parts up lost the split by
class. Occurrence ids (`EventSet::with_occurrence_ids`, #1383) keep both.[^note]

* The tower collapses each year's losses with one id into the occurrence's
  total (added in their order, dated and with the limit factor of the first
  loss), runs each layer on the loss basis on those totals with the same
  code as on events, and splits each occurrence's cession back to its
  losses pro rata to what each contributed. A surplus reads each risk.[^tower]
* A one-stage tower on an unlabelled set with ids gives each layer's ceded
  loss, reinstatement premium and key equal by their bits to the same tower
  on the set with each occurrence rolled up into one loss: the same maths
  on the same numbers. A 50 xs 50 layer with an annual limit of 80 cedes 50
  and 80 on the two years of the test, against 10 and 80 without ids.[^test]
* By class, the split adds up to the layer's ceded loss to rounding (1e-15
  relative on the hand example, 1e-12 over 3,000 simulated years); an
  inuring stage reads `sum(seen - ceded)` of an occurrence's losses, which
  is the rolled-up stage's input to rounding, not by its bits.[^test]
* A year in which no two losses share an id takes the old path untouched,
  so one class with unique ids, or ids that are all `None`, gives today's
  result bit for bit through `apply`, `apply_term` and `ceded_events`.[^test]
* Interlocking under risks attaching keys the share of each underwriting
  year by occurrence, so an occurrence split across two years and two
  classes uses at most one limit, as a single loss does.[^test]

## Year loss tables without occurrence ids

The same version 1 document produces different field counts across
releases. Both 0.7.1 readers returned seven fields.[^old-ylt][^old-fields]
In 0.8.0, `ylt_from_json` includes an eighth field, `occurrence_ids`,
with `None` in Python or `NULL` in R.[^ylt-fields][^ylt-list] A change
in the returned field count does not imply a change to the saved
document. A check of function arguments alone misses this difference.

[^old-ylt]: The R 0.7.1 list names test.
[^old-fields]: The Python 0.7.1 dictionary comparison.
[^ylt-fields]: The Python year loss table document tests.
[^ylt-list]: The R reader in `aggregate.R`.
[^test]: `validation/tests/aggregate_occurrence_ids.rs`.
[^tower]: `crates/prospicio-aggregate/src/reinsurance/tower.rs`, `year_by_event`.
[^note]: `docs/design/aggregate.md`, "One occurrence across classes (#1383)".
