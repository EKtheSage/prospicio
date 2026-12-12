---
type: Finding
title: Selected factors and the link mask use the same origin grain
description: A monthly percent-developed pattern can supply an annual factor even when there is no eligible observed link after exclusions.
tags: [reserving, selected-pattern, chain-ladder]
status: stable
generated: { by: codex/local-session, at: 2026-12-12T10:54:00Z }
verified: { by: process:ci, at: 2026-12-12T10:54:00Z }
sources:
  - id: py
    resource: ../../python/tests/test_reserving_selected_links.py
    title: Monthly selections on an annual triangle
  - id: r
    resource: ../../R/prospicio/tests/test-reserving-selected-links.R
    title: The same selection and an excluded origin on RAA
---

# A factor with no kept links

Take an annual triangle with one observed 12-to-24 month link. Exclude
its origin. With full weight on a monthly percent-developed pattern that
rises by 1/13 each month to 100% at month 13, the converted annual factor
is 2. Both rows of the link mask are false. Testing the pattern at its
original monthly ages would instead report no selected factor. A half
weight on the annual factor still requires an observed link (#1387).
