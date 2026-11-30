---
type: Finding
title: The event-loss table, Hawkes and frontier loops ran 4.6 to 12 times faster on 16 threads with the same bits once their years or structures ran in parallel
description: "On 200,000 simulated years, EventLossTable::simulate took 3,919 ms before the rest of #970 and 315 ms after on 16 threads, Hawkes::annual_counts 295 ms and 29 ms, Hawkes::event_set 672 ms and 105 ms; the frontiers of 120 or 500 structures 131 ms to 387 ms before and 24 ms to 60 ms after. simulate_events and simulate_events_weighted were already parallel by year and gained 15% to 17% from one buffer per block of 256 years instead of a vector per year. On one thread nothing got slower beyond the noise. Every result stayed the same bits, since each year draws from StreamRng::new(seed, year) and each structure from its own inputs, and the blocks and points are joined in their old order."
tags: [aggregate, pricing, performance, rayon, prospicio-aggregate, prospicio-pricing]
status: draft
generated: { by: claude-code/local-session, at: 2026-11-30T12:00:00Z }
sources:
  - id: issue
    resource: https://github.com/EKtheSage/risk-rs/issues/970
    title: "[P1] Aggregate: parallelize Tower::apply* / ceded_events and eliminate per-year heap allocations"
  - id: test
    resource: ../validation/tests/aggregate_pricing_970_threads.rs
    title: The thread tests, run by CI's Rust job, and the ignored benchmark bench_970_other_loops with a checksum of each result's bits
  - id: note
    resource: ../docs/design/aggregate.md
    title: Design note, "The tower's simulated years in parallel (#970)", decisions (e) and (f)
  - id: tower
    resource: tower-years-in-parallel.md
    title: The tower's part of #970, timed the same way
---

# The other simulation loops of #970 in parallel

`cargo test --release -p prospicio-validation --test validation
aggregate_pricing_970_threads::bench -- --ignored --nocapture` on a 16-core
Windows machine, `RAYON_NUM_THREADS=1` for one thread. The old and new
test binaries were copied out of the target directory and run one after
the other, three rounds on 16 threads and two on one, each scenario the
median of five runs; the table shows the smallest median of the rounds,
since other sessions' builds shared the cores and slowed some rounds by
two to four times. The events are Poisson(3) losses of a lognormal of
mean 10 and cv 2; the event loss table has 500 events with beta losses;
the Hawkes process has baseline 4, alpha 2 and beta 5 with a burn-in of
one year; the frontiers take a TVaR at 99% on 50,000 years (120
structures) or on a grid of 20,000 points (500 structures).

| Scenario | Before, 16 threads | After, 16 threads | Before, 1 thread | After, 1 thread |
|---|---|---|---|---|
| `simulate_events`, 200,000 years | 34.4 ms | 29.3 ms | 177.7 ms | 173.6 ms |
| `simulate_events`, 1,000 years | 0.29 ms | 0.34 ms | 1.00 ms | 0.83 ms |
| `simulate_events_weighted`, 200,000 years | 52.0 ms | 43.0 ms | 284.8 ms | 263.9 ms |
| `EventLossTable::simulate`, 200,000 years | 3,918.6 ms | 315.0 ms | 3,775.0 ms | 3,656.0 ms |
| `EventLossTable::simulate`, 1,000 years | 19.8 ms | 4.7 ms | 19.6 ms | 17.2 ms |
| `Hawkes::annual_counts`, 200,000 years | 294.7 ms | 29.0 ms | 267.3 ms | 245.7 ms |
| `Hawkes::annual_counts`, 1,000 years | 1.15 ms | 0.67 ms | 1.24 ms | 1.26 ms |
| `Hawkes::event_set`, 200,000 years | 671.8 ms | 104.7 ms | 633.0 ms | 574.7 ms |
| `frontier_events`, 50,000 years, 120 structures | 386.8 ms | 60.2 ms | 414.3 ms | 412.4 ms |
| `frontier_annual`, 50,000 years, 120 structures | 223.0 ms | 48.4 ms | 263.5 ms | 223.5 ms |
| `frontier_annual`, 1,000 years, 4 structures | 0.07 ms | 0.06 ms | 0.08 ms | 0.09 ms |
| `frontier_grid`, 20,000 points, 500 structures | 130.8 ms | 23.8 ms | 133.2 ms | 126.4 ms |

The benchmark's checksums of every result's bits were the same in every
run of both binaries, on one thread and on sixteen. The test checks the
years, weights, event ids, counts, times and frontier points on 1, 2, 3
and 8 threads against each other, and that the first 300 years of a run
are a 300-year run's, so a year depends only on its seed and index; no
checksum is pinned, since a seeded lognormal's bits may differ between
platforms' `exp`.

What the numbers say:

- The event loss table is slow per year (a beta quantile per event, about
  20 microseconds a year), so it gains most: 12 times on 16 threads.
  Its 1,000-year run gains four times because 1,000 years make only four
  blocks of 256: the block size, not the scaling, sets that limit.
- `simulate_events` was already parallel by year; one buffer per block of
  256 years instead of a vector per year took 15% off on 16 threads and a
  little on one. Its 1,000-year runs are within the noise, so the block
  size of 256 costs a small run nothing.
- A frontier's structure sorts tens of thousands of values, so a task of
  one structure is large enough and needs no minimum length, and a
  frontier of four structures stays below 0.1 ms either way. Many cheap
  structures (hundreds on a small grid) were not timed.

A rebuilt test binary gets a new hashed file name (`validation-<hash>.exe`)
and the old one stays in the target directory, so copy the binary to time
by its current name: the first "after" rounds here timed the old binary
twice, which at least measured the noise between identical runs (up to
two times on 16 threads).
