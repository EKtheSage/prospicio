---
type: Finding
title: Empty years and labels that appear only in aggregate losses survive an Arrow round trip
description: The event list and the aggregate amounts have different lengths. Year offsets preserve every year and dictionary slots retain whole label combinations, even when no event uses them.
tags: [prospicio-aggregate, arrow, reinsurance, provenance, bindings]
status: stable
generated: { by: codex/local-session, at: 2026-12-12T07:09:00Z }
verified: { by: process:ci, at: 2026-12-12T17:52:00Z }
sources:
  - id: run
    resource: ../validation/tests/aggregate_ipc.rs
    title: Rust files read by all three languages and a tower reapplied to restored years
  - id: layout
    resource: ../crates/prospicio-aggregate/src/monte_carlo/ipc/tests.rs
    title: List offsets and shared dictionary indices in an Arrow record batch
  - id: python
    resource: ../python/tests/test_aggregate_ipc.py
    title: Event and predictive file checks in Python
  - id: r
    resource: ../R/prospicio/tests/test-aggregate-ipc.R
    title: Event and predictive file checks in R
  - id: keys
    resource: ../R/prospicio/tests/test-aggregate-event-keys.R
    title: Exact event keys after a JSON or IPC round trip, printing and merging
---

# A year can have an aggregate loss and no events

The Rust example has five years with event counts `[0, 3, 0, 2, 0]`.
The offsets `[0, 0, 3, 3, 5, 5]` keep all five years. In year three,
the empty list of events sits beside two aggregate amounts, 5 and 6.
A table with only one row per loss would have no row for that year.
The liability label occurs only on the second aggregate column. Rebuilding
the label combinations from event rows alone would lose it.[^run]

The two label dictionaries share their indices. A class can appear in
several slots, once per distinct combination with a peril. Deduplicating
each dictionary separately would break the link between a column of
aggregate amounts and its combination.[^layout]

The tests in Python and R read the Rust files and check the signs of
zeros and the smallest positive double. The original random number seed
`9007199254740993` survives both formats as a decimal string.[^python][^r]
Converting it to an R double would give `9007199254740992`. Both
numbers therefore appear as decimal strings in `x@seed`. Below 2^53
the property remains numeric. Printing `2^53 - 1` with the default
`format()` can abbreviate significant digits even though the value is
exact. The print method now shows all digits for both types.[^keys]

An integer key has a second use. It identifies a column to select. The
two keys `9007199254740992` and `9007199254740993` become the same R
double. Displaying the entire affected integer dimension as decimal
strings keeps both columns separately selectable in R before and after
a JSON or Arrow round trip.[^r]

The Python test also prices 10,000 years of property and marine losses
with one aggregate amount per class and year. On Windows on 2026-12-12
that run had 32,067 losses and 392 empty years. Its Arrow file was
884,450 bytes and its UTF-8 JSON document was 1,498,155 bytes. The test
compares the results of applying the same tower after each round trip.
File sizes can change with the data and the writer.[^python]

In the same local check, R read both Python files and reapplied the
tower. All 10,000 rows of eight values matched bit for bit. Python
then reopened the R files and recovered the original years and the
same predictive distribution, including the run record.

[^run]: validation/tests/aggregate_ipc.rs
[^layout]: crates/prospicio-aggregate/src/monte_carlo/ipc/tests.rs
[^python]: python/tests/test_aggregate_ipc.py
[^r]: R/prospicio/tests/test-aggregate-ipc.R
[^keys]: R/prospicio/tests/test-aggregate-event-keys.R
