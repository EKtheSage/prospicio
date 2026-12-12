---
type: Finding
title: Premium restatements and point forecasts
description: Cutting both losses and premium at the training date keeps later restatements out of diagonal forecasts.
tags: [reserving, backtest]
status: stable
generated: { by: codex/local-session, at: 2026-12-12T09:01:00Z }
verified: { by: process:ci, at: 2026-12-12T09:18:00Z }
sources:
  - id: premium
    resource: ../validation/tests/reserving_point_backtest.rs
    title: RAA diagonal forecasts before and after a premium restatement
---

A single exposure vector per origin cannot represent a later restatement
of that origin's premium. On RAA with an added premium measure, replacing
only the 1990 diagonal by a different premium mix leaves the forecasts
for 1989 and 1990 unchanged when each fit uses the premium column through
the end of its training period. A positional prior must keep its original
origin labels when the last origins drop out of the training sample.
