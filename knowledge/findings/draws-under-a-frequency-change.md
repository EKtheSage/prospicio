---
type: Finding
title: Which simulations keep their losses when only the frequency changes
description: A simulation that draws the count from one uniform and then a fixed number of uniforms for each loss (simulate_events, simulate_events_weighted, EventLossTable::simulate, the last tested with every rate scaled together) already keeps loss j of a year bit for bit when the frequency changes; Hawkes event sets, whose times take a random number of uniforms, did not until their losses moved to sub-stream 1 (2026-12-10).
tags: [probability, aggregate, rng, substreams, common-random-numbers, hawkes]
status: stable
generated: { by: claude-code/local-session, at: 2026-12-10T12:00:00-08:00 }
verified: { by: process:ci, at: 2026-12-10T12:00:00-08:00 }
sources:
  - id: test
    resource: ../validation/tests/aggregate_hawkes_substreams.rs
    title: The baseline change test, the pinned times and counts, and the one-uniform count test
  - id: hawkes
    resource: ../crates/prospicio-aggregate/src/hawkes.rs
    title: Hawkes::event_set, times on sub-stream 0 and losses on sub-stream 1
  - id: rng
    resource: ../docs/design/rng.md
    title: Design note, RNG streams, stream allocation item 3 and the stability log
---

# Finding

Two runs that differ only in a frequency parameter compare cleanly (common
random numbers) when loss `j` of a year reads the same uniforms in both.
Whether it does depends on how many uniforms come before it, not on
sub-streams as such.[^rng]

* `simulate_events`, `simulate_events_weighted` (with or without a count
  proposal or a tail mixture) and `EventLossTable::simulate` draw the
  count from one uniform, since every counting family samples by inverse
  transform, then a fixed number for each loss (one, or two with a tail
  mixture or for a table's row pick and loss). Loss `j` reads the same
  uniforms whatever the frequency: over 2,000 years at two Poisson means,
  a Poisson against a negative binomial, and a table with every rate
  doubled, every shared loss was equal bit for bit.[^test] For an event
  loss table that holds only when every rate is scaled together: a change
  of one row's rate moves the row picks of the events, whose uniforms are
  read against the cumulative rates: with the first row's rate doubled,
  some years' shared losses differ.[^test]
* `Hawkes::event_set` drew its losses after the year's times on the same
  stream, and the times take a random number of uniforms (a Poisson count
  of immigrants with one time each, then a Poisson count of children for
  each event). With the baseline at 2 and at 3.5 and the random number
  seed 17, most years had a shared loss that differed (1,561 of 2,000
  with no burn-in, 1,660 with half a year: counts measured once on the
  commit before the change, outside what the tests verify). Since
  2026-12-10 the losses come from sub-stream 1 of the year's stream and
  every shared loss agrees; the times stay on sub-stream 0, the stream's start, so they and
  `annual_counts` kept their bits.[^hawkes][^test]

Still variable in width, and so not stable under a parameter change:
the risk profile's events (two or three uniforms by band), the ESG CIR
rate's exact step (a Poisson mixture and Gamma rejection) and the reinsurer
panels' t or Clayton factor (a Gamma variate by rejection). `rng.md` names
them as known.[^rng]

[^test]: validation/tests/aggregate_hawkes_substreams.rs, `a_change_of_baseline_leaves_the_shared_losses_bit_for_bit` and `a_count_from_one_uniform_already_leaves_the_shared_losses_as_they_were` (with the one-row change)
[^hawkes]: crates/prospicio-aggregate/src/hawkes.rs, `Hawkes::event_set`
[^rng]: docs/design/rng.md, stream allocation item 3 and the stability log
