---
type: Finding
title: A later input can share a simulation stream
description: Independent pairing of portfolios must check every input's random number stream, including when the first inputs differ.
tags: [simulation, provenance, event-set]
status: stable
generated: { by: codex/local-session, at: 2026-12-12T12:04:00Z }
verified: { by: process:ci, at: 2026-12-12T16:00:00Z }
sources:
  - id: overlap
    resource: ../validation/tests/aggregate_source_streams.rs
    title: Independent pairing, document round trips and BLAKE3 reference values
  - id: deals
    resource: ../validation/tests/pricing_deal_streams.rs
    title: Tower streams through the written and investor sides of a saved book
  - id: panel
    resource: ../validation/tests/aggregate_panel_streams.rs
    title: Independent joins check a shared default stream separately from losses
  - id: counts
    resource: ../validation/tests/aggregate_hawkes_substreams.rs
    title: Stability of loss amounts under a changed frequency
---

# Stream overlap in a portfolio

Merge simulated events from runs 17 and 55 with the same stream scheme.
Pairing that result independently with another result from run 55 reuses
random numbers. Looking only at 17 would miss the overlap. Reversing the
two inputs preserves overlap but changes replay order.

With run number 1395 the component labels `attritional` and `property` give
8578253984056555508 under the v1 convention. The single label `cat` gives
18287528724739682162. Both were checked with the Python BLAKE3 package,
using a byte tag, an eight-byte little-endian length and the bytes of each
field in order. Separate length prefixes distinguish (`ab`, `c`) from
(`a`, `bc`).

A blend using stream 99 to choose between models from streams 17 and
55 uses three streams. Checking only 99 misses dependence on model 55.
Checking only 17 and 55 incorrectly reports a replay if 99 changes.
A second year of cover and a separate aggregate loss have the same
effect on independence. Replacing the aggregate input removes the old
stream but leaves the event streams in place.[^overlap]

Reordering otherwise independent portfolios using the same random
number key for a copula and an Iman-Conover shuffle can also share
draws. The second group or component and the second simulation both
use stream 1. Iman-Conover leaves the first score column in order.
With one component it draws only for an optional row shuffle, which
also uses stream 1.
For correlated years, sorting by the event and aggregate sum can reverse the order of
the event rows. Changing the aggregate amounts afterwards leaves that
ordering in place, so the original stream still matters. A year loss
table resampled with key 55 uses that key for year selection
even when the original loss samplers are unknown.[^overlap]

A tower result built from streams 17 and 55 has the same two inputs on
the buyer and seller sides. Converting only its numeric columns loses
both identities. A saved book can then look independent of another
result using 55. Retaining the tower record on each deal makes this
reuse visible in book amounts and calendar years. A manual deal in
the book has unknown provenance and prevents a full replay claim.[^deals]

With zero default correlation and a default probability of one half,
two panels using key 99 agree on all 256 default indicators, even
when their loss inputs come from 17 and 18 versus 55 and 56. Annual,
term and payout views start row `i` at stream `(3 << 62) + i`. The scheme
`chacha20/reinsurer-default/v1` identifies that block. Swapping keys
between losses and defaults therefore shares no draws.[^panel]

[^panel]: validation/tests/aggregate_panel_streams.rs
[^deals]: validation/tests/pricing_deal_streams.rs
[^overlap]: validation/tests/aggregate_source_streams.rs
