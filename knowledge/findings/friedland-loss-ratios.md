---
type: Finding
title: Reported and ultimate ratios for Friedland's U.S. Industry Auto
description: The latest diagonal counts each accident year's earned premium once, including when the source repeats it at every age.
tags: [reserving, friedland, loss-ratio, guides]
status: stable
generated: { by: codex/local-session, at: 2026-12-14T08:31:00Z }
verified: { by: codex/local-session, at: 2026-12-14T08:31:00Z }
sources:
  - id: data
    resource: ../validation/data/friedland_us_auto.csv
    title: Friedland chapter 7 Exhibit I and chapter 8 Exhibit II
  - id: py
    resource: ../python/tests/test_guides_plotting.py
    title: Python checks of the chart values
  - id: r
    resource: ../R/prospicio/tests/test-guides-plotting.R
    title: R checks of the chart values
---

At 31 December 2007, U.S. Industry Auto has 55 observed cells for ten
accident years. The latest diagonal gives reported losses of 543,481,587
and earned premium of 820,771,905 in thousands of dollars. The portfolio
reported ratio is 66.2%. A sum over all cells would count the 1998
premium ten times and the 2007 premium once.[^data]

For 2007 alone the same measures are 48,853,563 and 95,176,240. The
reported ratio is 51.3%. Friedland's factor of 1.292 gives an ultimate
of 63,118,803 to the nearest thousand dollars and a ratio of 66.3%.
The portfolio development ratio is 69.3%.[^py][^r]
