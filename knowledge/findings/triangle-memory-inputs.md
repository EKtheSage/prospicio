---
type: Finding
title: The RAA workbook as an in-memory triangle
description: Typed rows and a workbook stream retain the values and observation mask of the CSV.
tags: [reserving, data, spreadsheet]
status: stable
generated: { by: codex/local-session, at: 2026-12-12T08:23:00Z }
verified: { by: process:ci, at: 2026-12-12T09:18:00Z }
sources:
  - id: workbook
    resource: ../validation/data/raa.xlsx
    title: RAA data sheets
  - id: comparison
    resource: ../validation/tests/reserving_memory_intake.rs
    title: Typed rows, Excel bytes and CSV comparisons
---

The first sheet of the RAA workbook gives a wide triangle and the
`long` sheet supplies date cells for its origins. Both yield the same
observations and ages from memory. The `bad` sheet still identifies its
invalid amount at C3.[^workbook][^comparison]

[^workbook]: RAA workbook fixture.
[^comparison]: In-memory triangle comparisons.
